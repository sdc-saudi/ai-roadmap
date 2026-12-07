/* Render KaTeX equations safely on initial load and Material instant navigation */
(function () {
  "use strict";

  function renderAllMath() {
    if (typeof renderMathInElement !== "function") {
      return;
    }
    var elements = document.querySelectorAll(".arithmatex");
    for (var i = 0; i < elements.length; i += 1) {
      renderMathInElement(elements[i], {
        delimiters: [
          { left: "\\[", right: "\\]", display: true },
          { left: "\\(", right: "\\)", display: false },
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false }
        ],
        throwOnError: false
      });
    }
  }

  if (typeof document$ !== "undefined" && document$ && typeof document$.subscribe === "function") {
    document$.subscribe(renderAllMath);
  } else {
    document.addEventListener("DOMContentLoaded", renderAllMath);
  }
})();
