document.addEventListener("DOMContentLoaded", () => {
  const sidebar = document.querySelector(".wy-nav-side");
  const toolbar = document.querySelector(".wy-nav-top");
  const toggle = toolbar.querySelector(".circx-menu");
  const desktopParent = sidebar.parentNode;
  const mobile = window.matchMedia("(max-width: 768px)");

  sidebar.id = "circx-navigation";
  toggle.setAttribute("aria-controls", sidebar.id);

  function setExpanded(expanded) {
    toggle.setAttribute("aria-expanded", String(expanded));
    sidebar.hidden = mobile.matches && !expanded;
  }

  function updateLayout() {
    if (mobile.matches) {
      // Keep keyboard and screen-reader order consistent with the mobile layout.
      toolbar.after(sidebar);
    } else {
      desktopParent.prepend(sidebar);
    }
    toggle.hidden = !mobile.matches;
    setExpanded(false);
  }

  toggle.addEventListener("click", () => {
    setExpanded(toggle.getAttribute("aria-expanded") === "false");
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && toggle.getAttribute("aria-expanded") === "true") {
      setExpanded(false);
      toggle.focus();
    }
  });

  sidebar.addEventListener("click", (event) => {
    const link = event.target.closest("a[href]");
    if (mobile.matches && link && !event.target.closest("button")) {
      setExpanded(false);
    }
  });

  mobile.addEventListener("change", updateLayout);
  updateLayout();
});
