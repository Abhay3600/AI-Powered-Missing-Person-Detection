import { clearNode, h } from "./ui.js";

function normalizePath(pathname) {
  if (!pathname || pathname === "/") return "/";
  const trimmed = pathname.replace(/\/+$/, "");
  return trimmed || "/";
}

function notFoundView() {
  return {
    title: "Page not found",
    render(root) {
      clearNode(root);
      root.appendChild(
        h(
          "section",
          { class: "card" },
          h("h2", { class: "card-title", text: "Page not found" }),
          h("p", { class: "empty-hint", text: "The requested view does not exist." }),
          h("a", { class: "btn btn-primary", href: "/", dataset: { nav: "true" }, text: "Return to Dashboard" }),
        ),
      );
    },
    destroy() {},
  };
}

export function createRouter({ routes, root, titleEl, ctx }) {
  let currentView = null;
  let currentPath = null;

  function highlightNav(path) {
    const links = document.querySelectorAll(".nav-link[data-route]");
    links.forEach((link) => {
      const isMatch = link.getAttribute("data-route") === path;
      link.classList.toggle("active", isMatch);
      if (isMatch) {
        link.setAttribute("aria-current", "page");
      } else {
        link.removeAttribute("aria-current");
      }
    });
  }

  function renderPath(rawPath, { push = false } = {}) {
    const path = normalizePath(rawPath);
    if (push && window.location.pathname !== path) {
      window.history.pushState({}, "", path);
    }

    if (currentView && typeof currentView.destroy === "function") {
      try {
        currentView.destroy();
      } catch {
        // never let a previous view's teardown break navigation
      }
    }

    const viewFactory = routes[path] || notFoundView;
    const view = typeof viewFactory === "function" ? viewFactory() : viewFactory;
    currentView = view;
    currentPath = path;

    const pageTitle = view.title || "TraceAI";
    if (titleEl) titleEl.textContent = pageTitle;
    document.title = `TraceAI — ${pageTitle}`;
    highlightNav(path);

    clearNode(root);
    view.render(root, ctx);
  }

  function handleClick(evt) {
    if (evt.defaultPrevented || evt.button !== 0 || evt.metaKey || evt.ctrlKey || evt.shiftKey || evt.altKey) {
      return;
    }
    const anchor = evt.target.closest("a[data-nav]");
    if (!anchor) return;
    const href = anchor.getAttribute("href");
    if (!href || !href.startsWith("/")) return;
    evt.preventDefault();
    renderPath(href, { push: true });
  }

  function handlePopState() {
    renderPath(window.location.pathname, { push: false });
  }

  return {
    start() {
      document.addEventListener("click", handleClick);
      window.addEventListener("popstate", handlePopState);
      renderPath(window.location.pathname, { push: false });
    },
    navigate(path) {
      renderPath(path, { push: true });
    },
    currentPath() {
      return currentPath;
    },
    stop() {
      document.removeEventListener("click", handleClick);
      window.removeEventListener("popstate", handlePopState);
      if (currentView && typeof currentView.destroy === "function") {
        currentView.destroy();
      }
    },
  };
}
