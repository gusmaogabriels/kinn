/* Translate a snapshot of Gabriel's browser playground into a kinnlib 1.0 problem. */
function convertPlayground(snapshot) {
  const {species, stoichiometry, experiments, currentRates, trueRates, training: t} = snapshot;
  const inverse = t.mode === "inverse";
  const measuredForward = t.mode === "fwd_data";
  if (measuredForward && t.algorithm === "mle") throw Error("Select manual weighting for the Forward + Data Python example.");
  if (t.optimizer !== "adam") throw Error("Select Adam in the playground to export this setup.");
  const arch = e => ({layers: e.hiddenLayers, activations: e.activations});
  const surrogate = arch(experiments[0]);
  if (experiments.some(e => JSON.stringify(arch(e)) !== JSON.stringify(surrogate))) throw Error("Use the same layer sizes and activations in each experiment for a shared Python input.");
  if (!surrogate.activations.every(a => ["tanh","sigmoid","swish","softplus","sin","gaussian"].includes(a))) throw Error("Choose a supported activation such as tanh or swish before exporting.");
  const method = t.algorithm === "mle" ? "mle" : "fixed";
  const problem = {schema_version: 1, mode: inverse ? "inverse" : "forward", method, species, stoichiometry, surrogate, training: {learning_rate:t.learningRate, learning_rate_schedule:"constant"}};
  const rates = inverse ? currentRates : trueRates;
  if (!rates.every(k => Number.isFinite(k) && k>0)) throw Error("Each exported directional rate must be positive.");
  problem[inverse ? "initial_rate_constants" : "rate_constants"] = rates;
  if (measuredForward) {
    if (!(t.alpha > 0)) throw Error("Select a positive physics weight.");
    problem.example = "forward_data";
    problem.training = {learning_rate:t.learningRate, physics_weight:t.alpha, steps:3000};
    problem.datasets = experiments.map(e => {
      if (!e.times.length || !e.collocationTimes.length) throw Error("Select at least one training sample and physics point.");
      if (!e.allTimes || !e.allObservations) throw Error("Reload the playground to include future sample measurements.");
      const future = {times:[], values:[]};
      e.allTimes.forEach((time, index) => {
        if (time > e.tEnd + 1e-9) {
          future.times.push(time);
          future.values.push(e.allObservations[index]);
        }
      });
      return {times:e.times, values:e.observations, collocation_times:e.collocationTimes, future};
    });
    return {problem, notes:"Python trains a fresh network for 3,000 Adam steps using the exported measurements, fixed rates and physics sample times. It predicts concentrations at the crosses and saves those predictions and their root mean square error in kinn_forward_result.json."};
  }
  if (inverse) {
    problem.observed_species = species;
    if (method === "fixed") {
      if (!(t.alpha>0)) throw Error("Set a positive physics weight to export this fixed-weight inverse problem.");
      problem.training.alpha = 1/t.alpha;
    }
  }
  const notes = new Set();
  problem.datasets = experiments.map((e,i) => {
    const sortedUnique = a => Array.from(new Set(a)).sort((a,b)=>a-b);
    const times = inverse ? e.times : sortedUnique([0,...(e.allTimes || e.times),...e.collocationTimes]);
    if(times.length<3 || times.some((x,j)=>!Number.isFinite(x)||(j>0&&x<=times[j-1]))) throw Error("Experiment "+(i+1)+" needs at least three distinct observation times in increasing order.");
    const lo=times[0], hi=times[times.length-1];
    const inside=sortedUnique(e.collocationTimes.filter(x=>x>=lo && x<=hi));
    if(inside.length<3) throw Error("Widen the observation window to include at least three distinct collocation times.");
    if(e.collocationTimes.some(x=>x<lo||x>hi)) notes.add("The browser also samples physics outside the measurement interval. The Python solver uses only the points inside it.");
    if (!inverse && hi > inside[inside.length - 1] + 1e-9) {
      const cutoff = Number(inside[inside.length - 1].toPrecision(5));
      notes.add("Experiment " + (i + 1) + " checks the equations through t = " + cutoff +
        " and returns predictions through t = " + Number(hi.toPrecision(5)) +
        ". Inspect physical_checks for negative extrapolated concentrations.");
    }
    const row={times,collocation_times:inside};
    if(lo===0) row.initial_state=e.initialState; else notes.add("The observation window begins after zero, so the time-zero state is omitted.");
    if(inverse) row.values=e.observations;
    return row;
  });
  if(inverse && method==="fixed") notes.add("The two objectives weight opposite terms; Python uses the reciprocal of the playground’s physics weight.");
  if (inverse) {
    const introduction = "Python starts a fresh fit from the rates currently displayed in the figure. kinn.solve fits the rates and concentrations, then saves them with the stopping status in kinn_inverse_result.json.";
    return {problem, notes:[introduction, ...notes].join(" ")};
  }
  notes.add("Python uses the exported physics sample times and its own stopping criteria.");
  return {problem,notes:[...notes].join(" ")};
}

function connectExporter(area, panel) {
  const frame = area.querySelector("iframe");
  if(!panel||panel.hidden||!frame) return;
  const status=panel.querySelector("[data-status]"), command=panel.querySelector("[data-command]"), code=panel.querySelector("[data-python]"), note=panel.querySelector("[data-note]");
  const origin=new URL(frame.src).origin;
  const downloads=[panel.querySelector("[data-json]"), panel.querySelector("[data-script]")];
  let previous="", pending="", lastResponse=0, requestedDownload=null;
  function clearLinks(){for(const a of downloads){if(a.hasAttribute("href"))URL.revokeObjectURL(a.href);a.removeAttribute("href");a.hidden=true;}}
  function message(text){previous="";clearLinks();status.textContent=text;panel.querySelector("details").hidden=true;code.textContent="";command.hidden=true;note.textContent="";}
  function refresh(){pending=String(++refresh.sequence);frame.contentWindow.postMessage({type:"kinn:export-request",version:1,requestId:pending},origin);}
  refresh.sequence=0;
  window.addEventListener("message",event=>{
    const d=event.data;
    if(event.origin!==origin || event.source!==frame.contentWindow || !d || d.type!=="kinn:export-response" || d.version!==1 || d.requestId!==pending)return;
    lastResponse=Date.now();
    try{
      if(d.error)throw Error(d.error);
      const {problem,notes}=convertPlayground(d.problem);
      const json=JSON.stringify(problem,null,2);
      if(json===previous && requestedDownload===null)return;
      const stem = "kinn_" + problem.mode;
      const inputFile = stem + ".json";
      const scriptFile = "train_" + problem.mode + ".py";
      const resultFile = stem + "_result.json";
      const measuredForward = problem.example === "forward_data";
      const implementation = measuredForward ? document.getElementById("kinn-forward-data-python").textContent.trim() : "from kinn import solve";
      const imports = "import json\nfrom pathlib import Path\n\n" + implementation + "\n\n";
      const train = (measuredForward ? "result = train_forward(problem)\n" : "result = solve(problem)\n") +
        'Path("' + resultFile + '").write_text(json.dumps(result, indent=2))\n' +
        'print(result["status"], result["rate_constants"])\n';
      code.textContent = imports + 'problem = json.loads(Path("' + inputFile + '").read_text())\n' + train;
      const py = "# Requires Python 3.11+ and kinnlib==1.0\n" + imports +
        "problem = json.loads(r" + "'".repeat(3) + json.replaceAll("'", "\\u0027") + "'".repeat(3) + ")\n\n" + train;
      downloads[0].download = inputFile;
      downloads[1].download = scriptFile;
      clearLinks(); previous=json;
      [json,py].forEach((s,i)=>{downloads[i].href=URL.createObjectURL(new Blob([s],{type:i?"text/x-python":"application/json"}));downloads[i].hidden=false;});
      const times = problem.datasets.reduce((sum, row) => sum + row.times.length, 0);
      const future = problem.datasets.reduce((sum, row) => sum + (row.future?.times.length || 0), 0);
      status.textContent = problem.species.join(", ") + " · " + times + " sample times" +
        (future ? " · " + future + " held-out times" : "");
      panel.querySelector("details").hidden=false;
      command.hidden=false;
      command.textContent="python -m pip install kinnlib==1.0\npython "+scriptFile;
      note.textContent=notes;
      if(requestedDownload!==null){
        const link=downloads[requestedDownload], save=document.createElement("a");
        save.href=link.href;save.download=link.download;document.body.appendChild(save);save.click();save.remove();requestedDownload=null;
      }
    }catch(e){requestedDownload=null;message(e.message);}
  });
  downloads.forEach((link,index)=>link.addEventListener("click",event=>{
    event.preventDefault(); requestedDownload=index; refresh();
  }));
  frame.addEventListener("load",refresh);

  const poll=setInterval(()=>{if(document.hidden)return;if(lastResponse && Date.now()-lastResponse>7000){message("Waiting for the playground to reconnect.");lastResponse=0;} refresh();},1500);
  window.addEventListener("pagehide",()=>clearInterval(poll),{once:true});
}

document.addEventListener("DOMContentLoaded", () => {
  for (const area of document.querySelectorAll(".kinn-playground")) {
    connectExporter(area, area.parentElement.querySelector(".kinn-export"));
  }
});
