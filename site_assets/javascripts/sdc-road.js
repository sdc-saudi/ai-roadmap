/* SDC AI Roadmap — Interactive Winding SVG WideRoad, Horizontal Playground & Motion Engine */
(function () {
  "use strict";

  var SVG_NS = "http://www.w3.org/2000/svg";
  var LEVEL_COLORS = {
    1: "#2D936C",
    2: "#1C6B53",
    3: "#12483A",
    4: "#1D2C28"
  };

  var scrollState = {
    rafPending: false,
    beaconTarget: 0,
    beaconCurrent: 0,
    beaconAnimId: 0
  };

  function isReducedMotion() {
    return window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  }

  function svgEl(tag, attrs) {
    var el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      var keys = Object.keys(attrs);
      for (var i = 0; i < keys.length; i += 1) {
        el.setAttribute(keys[i], String(attrs[keys[i]]));
      }
    }
    return el;
  }

  function htmlEl(tag, className, text) {
    var el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined && text !== null) el.textContent = text;
    return el;
  }

  /* 1. Micro-Confetti Burst on Unit Completion */
  function burstConfetti(originEl) {
    if (isReducedMotion() || !originEl || typeof originEl.getBoundingClientRect !== "function") {
      return;
    }
    var rect = originEl.getBoundingClientRect();
    if (!rect.width && !rect.height) return;
    var cx = rect.left + rect.width / 2;
    var cy = rect.top + rect.height / 2;
    var colors = ["#B8F27C", "#86D957", "#F5C451", "#53B88C", "#FFFFFF"];
    var dots = [];

    for (var i = 0; i < 18; i += 1) {
      var dot = document.createElement("span");
      dot.className = "sdc-confetti-dot";
      dot.style.left = cx + "px";
      dot.style.top = cy + "px";
      dot.style.backgroundColor = colors[i % colors.length];
      document.body.appendChild(dot);
      dots.push({
        el: dot,
        angle: (Math.PI * 2 * i) / 18 + (Math.random() - 0.5) * 0.35,
        dist: 36 + Math.random() * 52
      });
    }

    window.requestAnimationFrame(function () {
      for (var j = 0; j < dots.length; j += 1) {
        var tx = Math.cos(dots[j].angle) * dots[j].dist;
        var ty = Math.sin(dots[j].angle) * dots[j].dist - 12;
        dots[j].el.style.transform = "translate(" + tx.toFixed(1) + "px, " + ty.toFixed(1) + "px) scale(0.4)";
        dots[j].el.style.opacity = "0";
      }
    });

    window.setTimeout(function () {
      for (var k = 0; k < dots.length; k += 1) {
        if (dots[k].el.parentNode) dots[k].el.parentNode.removeChild(dots[k].el);
      }
    }, 740);
  }

  /* 2. Top Reading Progress Hairline */
  function ensureReadProgressBar() {
    var barWrap = document.getElementById("sdc-read-progress");
    if (!barWrap) {
      barWrap = htmlEl("div", "sdc-read-progress");
      barWrap.id = "sdc-read-progress";
      var bar = htmlEl("div", "sdc-read-progress-bar");
      bar.id = "sdc-read-progress-bar";
      barWrap.appendChild(bar);
      document.body.appendChild(barWrap);
    }
    updateReadProgressBar();
  }

  function updateReadProgressBar() {
    var bar = document.getElementById("sdc-read-progress-bar");
    if (!bar) return;
    var doc = document.documentElement;
    var maxScroll = Math.max(1, doc.scrollHeight - window.innerHeight);
    var ratio = Math.max(0, Math.min(1, window.scrollY / maxScroll));
    bar.style.width = (ratio * 100).toFixed(1) + "%";
  }

  /* 3. Hero Parallax & Track Card Spotlight Glow */
  function bindAmbientEffects() {
    var heroStage = document.querySelector(".sdc-hero-stage");
    if (heroStage && !heroStage.dataset.sdcParallaxBound && !isReducedMotion()) {
      heroStage.dataset.sdcParallaxBound = "1";
      heroStage.addEventListener("mousemove", function (ev) {
        var rect = heroStage.getBoundingClientRect();
        var nx = (ev.clientX - rect.left) / rect.width - 0.5;
        var ny = (ev.clientY - rect.top) / rect.height - 0.5;
        var chips = heroStage.querySelectorAll(".sdc-hud-chip");
        for (var i = 0; i < chips.length; i += 1) {
          var factor = i % 2 === 0 ? 10 : -10;
          chips[i].style.transform =
            "translate(" + (nx * factor).toFixed(1) + "px, " + (ny * factor).toFixed(1) + "px)";
        }
      });
      heroStage.addEventListener("mouseleave", function () {
        var chips = heroStage.querySelectorAll(".sdc-hud-chip");
        for (var i = 0; i < chips.length; i += 1) {
          chips[i].style.transform = "";
        }
      });
    }

    var cards = document.querySelectorAll(".sdc-track-card");
    for (var c = 0; c < cards.length; c += 1) {
      if (!cards[c].dataset.sdcSpotBound) {
        cards[c].dataset.sdcSpotBound = "1";
        cards[c].addEventListener("mousemove", function (ev) {
          var card = ev.currentTarget;
          var r = card.getBoundingClientRect();
          card.style.setProperty("--mx", ev.clientX - r.left + "px");
          card.style.setProperty("--my", ev.clientY - r.top + "px");
        });
      }
    }
  }

  /* 4. Classic Table Wrapper & View Switcher */
  function setupClassicViewAndSwitcher() {
    var shell = document.querySelector(".sdc-road-shell");
    var divider = document.querySelector(".sdc-table-divider");
    if (!shell || !divider) return;

    var classicWrap = divider.nextElementSibling;
    if (!classicWrap || !classicWrap.classList.contains("sdc-classic-view")) {
      classicWrap = htmlEl("div", "sdc-classic-view is-collapsed");
      var siblings = [];
      var cursor = divider.nextSibling;
      while (cursor) {
        siblings.push(cursor);
        cursor = cursor.nextSibling;
      }
      divider.parentNode.insertBefore(classicWrap, divider.nextSibling);
      for (var i = 0; i < siblings.length; i += 1) {
        classicWrap.appendChild(siblings[i]);
      }
    }

    var stage = shell.querySelector(".sdc-road-stage");
    var hud = shell.querySelector(".sdc-level-hud");
    var viewBtns = shell.querySelectorAll(".sdc-view-btn[data-view]");
    for (var b = 0; b < viewBtns.length; b += 1) {
      if (!viewBtns[b].dataset.sdcBound) {
        viewBtns[b].dataset.sdcBound = "1";
        viewBtns[b].addEventListener("click", function (ev) {
          var targetView = ev.currentTarget.dataset.view;
          for (var j = 0; j < viewBtns.length; j += 1) {
            viewBtns[j].classList.toggle("is-active", viewBtns[j] === ev.currentTarget);
          }
          var showTable = targetView === "table";
          if (stage) stage.classList.toggle("is-hidden", showTable);
          if (hud) hud.style.display = showTable ? "none" : "";
          classicWrap.classList.toggle("is-collapsed", !showTable);
          if (!showTable) {
            window.requestAnimationFrame(drawVerticalRoad);
          }
        });
      }
    }
  }

  /* 5. Vertical Winding S-Curve WideRoad Renderer */
  var activeVerticalSpine = null;
  var activeVerticalDash = null;
  var activeBeaconOuter = null;
  var activeBeaconInner = null;

  function drawVerticalRoad() {
    var stage = document.querySelector(".sdc-road-stage");
    if (!stage || stage.classList.contains("is-hidden")) return;
    var svg = stage.querySelector(".sdc-road-svg");
    if (!svg) return;

    var milestones = stage.querySelectorAll(".sdc-milestone");
    if (!milestones.length) return;

    var isDesktop = window.innerWidth >= 760;
    for (var i = 0; i < milestones.length; i += 1) {
      var anchor = milestones[i].querySelector(".sdc-node-anchor");
      if (!anchor) continue;
      if (isDesktop) {
        var wavePx = Math.round(Math.sin(i * 0.72) * 44);
        anchor.style.setProperty("--pin-shift", wavePx + "px");
      } else {
        anchor.style.setProperty("--pin-shift", "0px");
      }
    }

    var stageRect = stage.getBoundingClientRect();
    var w = Math.max(100, Math.round(stageRect.width));
    var h = Math.max(100, Math.round(stageRect.height));
    svg.setAttribute("viewBox", "0 0 " + w + " " + h);
    svg.setAttribute("width", String(w));
    svg.setAttribute("height", String(h));

    while (svg.firstChild) {
      svg.removeChild(svg.firstChild);
    }

    var defs = svgEl("defs");
    var glowGrad = svgEl("linearGradient", { id: "sdcDoneNeon", x1: "0%", y1: "0%", x2: "0%", y2: "100%" });
    glowGrad.appendChild(svgEl("stop", { offset: "0%", "stop-color": "#53B88C" }));
    glowGrad.appendChild(svgEl("stop", { offset: "50%", "stop-color": "#B8F27C" }));
    glowGrad.appendChild(svgEl("stop", { offset: "100%", "stop-color": "#F5C451" }));
    defs.appendChild(glowGrad);
    svg.appendChild(defs);

    var pts = [];
    for (var m = 0; m < milestones.length; m += 1) {
      var mEl = milestones[m];
      var mAnchor = mEl.querySelector(".sdc-node-anchor");
      var mCard = mEl.querySelector(".sdc-road-card");
      if (!mAnchor) continue;
      var aRect = mAnchor.getBoundingClientRect();
      var cx = aRect.left - stageRect.left + aRect.width / 2;
      var cy = aRect.top - stageRect.top + aRect.height / 2;
      var lvlNum = parseInt(mEl.dataset.levelNum || "1", 10);
      var pctVal = parseInt(mEl.getAttribute("data-pct") || "0", 10);

      var cardEdgeX = cx;
      var cardMidY = cy;
      if (mCard) {
        var cRect = mCard.getBoundingClientRect();
        cardMidY = cRect.top - stageRect.top + cRect.height / 2;
        cardEdgeX =
          cRect.left > aRect.left
            ? cRect.left - stageRect.left
            : cRect.right - stageRect.left;
      }

      pts.push({
        x: cx,
        y: cy,
        lvl: lvlNum,
        done: pctVal === 100,
        cardEdgeX: cardEdgeX,
        cardMidY: cardMidY
      });
    }
    if (pts.length < 2) return;

    var gHalo = svgEl("g");
    var gConnectors = svgEl("g");
    var gShoulders = svgEl("g");
    var gRoad = svgEl("g");
    var fullD = "M " + pts[0].x.toFixed(1) + " " + pts[0].y.toFixed(1);

    for (var k = 0; k < pts.length; k += 1) {
      var pt = pts[k];
      gConnectors.appendChild(
        svgEl("line", {
          x1: pt.x.toFixed(1),
          y1: pt.y.toFixed(1),
          x2: pt.cardEdgeX.toFixed(1),
          y2: pt.cardMidY.toFixed(1),
          stroke: pt.done ? "rgba(184, 242, 124, 0.55)" : "rgba(83, 184, 140, 0.28)",
          "stroke-width": pt.done ? "2.4" : "1.6",
          "stroke-dasharray": pt.done ? "none" : "4 4"
        })
      );

      if (k === 0) continue;
      var p0 = pts[k - 1];
      var p1 = pt;
      var dy = p1.y - p0.y;
      var c1y = p0.y + dy * 0.48;
      var c2y = p1.y - dy * 0.48;
      var segD =
        "M " + p0.x.toFixed(1) + " " + p0.y.toFixed(1) +
        " C " + p0.x.toFixed(1) + " " + c1y.toFixed(1) +
        ", " + p1.x.toFixed(1) + " " + c2y.toFixed(1) +
        ", " + p1.x.toFixed(1) + " " + p1.y.toFixed(1);

      fullD +=
        " C " + p0.x.toFixed(1) + " " + c1y.toFixed(1) +
        ", " + p1.x.toFixed(1) + " " + c2y.toFixed(1) +
        ", " + p1.x.toFixed(1) + " " + p1.y.toFixed(1);

      var color = LEVEL_COLORS[p1.lvl] || LEVEL_COLORS[1];
      gHalo.appendChild(
        svgEl("path", {
          d: segD,
          fill: "none",
          stroke: color,
          "stroke-width": "42",
          "stroke-linecap": "round",
          opacity: "0.14"
        })
      );
      gShoulders.appendChild(
        svgEl("path", {
          d: segD,
          fill: "none",
          stroke: "rgba(184, 242, 124, 0.25)",
          "stroke-width": "32",
          "stroke-linecap": "round"
        })
      );
      gRoad.appendChild(
        svgEl("path", {
          d: segD,
          fill: "none",
          stroke: color,
          "stroke-width": "26",
          "stroke-linecap": "round"
        })
      );
    }

    var dashPath = svgEl("path", {
      d: fullD,
      fill: "none",
      stroke: "rgba(255, 255, 255, 0.72)",
      "stroke-width": "2.4",
      "stroke-dasharray": "10 12",
      "stroke-linecap": "round"
    });

    /* Highlight completed edge span */
    var lastDoneIdx = -1;
    for (var dIdx = pts.length - 1; dIdx >= 0; dIdx -= 1) {
      if (pts[dIdx].done) {
        lastDoneIdx = dIdx;
        break;
      }
    }
    var gDone = svgEl("g");
    if (lastDoneIdx >= 1) {
      var doneD = "M " + pts[0].x.toFixed(1) + " " + pts[0].y.toFixed(1);
      for (var d = 1; d <= lastDoneIdx; d += 1) {
        var dp0 = pts[d - 1];
        var dp1 = pts[d];
        var ddy = dp1.y - dp0.y;
        doneD +=
          " C " + dp0.x.toFixed(1) + " " + (dp0.y + ddy * 0.48).toFixed(1) +
          ", " + dp1.x.toFixed(1) + " " + (dp1.y - ddy * 0.48).toFixed(1) +
          ", " + dp1.x.toFixed(1) + " " + dp1.y.toFixed(1);
      }
      gDone.appendChild(
        svgEl("path", {
          d: doneD,
          fill: "none",
          stroke: "url(#sdcDoneNeon)",
          "stroke-width": "7",
          "stroke-linecap": "round",
          opacity: "0.92"
        })
      );
    }

    /* Invisible full spine for getPointAtLength */
    var hiddenSpine = svgEl("path", {
      d: fullD,
      fill: "none",
      stroke: "none"
    });

    var beaconOuter = svgEl("circle", {
      cx: pts[0].x.toFixed(1),
      cy: pts[0].y.toFixed(1),
      r: "14",
      fill: "rgba(184, 242, 124, 0.28)"
    });
    var beaconInner = svgEl("circle", {
      cx: pts[0].x.toFixed(1),
      cy: pts[0].y.toFixed(1),
      r: "6.5",
      fill: "#B8F27C",
      stroke: "#03120E",
      "stroke-width": "2"
    });

    svg.appendChild(gHalo);
    svg.appendChild(gConnectors);
    svg.appendChild(gShoulders);
    svg.appendChild(gRoad);
    svg.appendChild(gDone);
    svg.appendChild(dashPath);
    svg.appendChild(hiddenSpine);
    svg.appendChild(beaconOuter);
    svg.appendChild(beaconInner);

    activeVerticalSpine = hiddenSpine;
    activeVerticalDash = dashPath;
    activeBeaconOuter = beaconOuter;
    activeBeaconInner = beaconInner;

    syncVerticalScrollVisuals(true);
  }

  function syncVerticalScrollVisuals(immediate) {
    var stage = document.querySelector(".sdc-road-stage");
    if (!stage || stage.classList.contains("is-hidden") || !activeVerticalSpine) return;

    if (activeVerticalDash && !isReducedMotion()) {
      activeVerticalDash.style.strokeDashoffset = String(-((window.scrollY * 0.36) % 44));
    }

    var rect = stage.getBoundingClientRect();
    var focusY = window.innerHeight * 0.42 - rect.top;
    var ratio = Math.max(0, Math.min(1, focusY / Math.max(1, rect.height)));
    scrollState.beaconTarget = ratio;
    if (immediate || isReducedMotion()) {
      scrollState.beaconCurrent = ratio;
      paintBeaconAt(ratio);
    } else if (!scrollState.beaconAnimId) {
      scrollState.beaconAnimId = window.requestAnimationFrame(animateBeacon);
    }
  }

  function paintBeaconAt(ratio) {
    if (!activeVerticalSpine || !activeBeaconOuter || !activeBeaconInner) return;
    try {
      var len = activeVerticalSpine.getTotalLength();
      var pt = activeVerticalSpine.getPointAtLength(Math.max(0, Math.min(len, ratio * len)));
      activeBeaconOuter.setAttribute("cx", pt.x.toFixed(1));
      activeBeaconOuter.setAttribute("cy", pt.y.toFixed(1));
      activeBeaconInner.setAttribute("cx", pt.x.toFixed(1));
      activeBeaconInner.setAttribute("cy", pt.y.toFixed(1));
    } catch (_err) {
      // ignore if detached
    }
  }

  function animateBeacon() {
    scrollState.beaconAnimId = 0;
    var diff = scrollState.beaconTarget - scrollState.beaconCurrent;
    if (Math.abs(diff) < 0.002) {
      scrollState.beaconCurrent = scrollState.beaconTarget;
      paintBeaconAt(scrollState.beaconCurrent);
      return;
    }
    scrollState.beaconCurrent += diff * 0.18;
    paintBeaconAt(scrollState.beaconCurrent);
    scrollState.beaconAnimId = window.requestAnimationFrame(animateBeacon);
  }

  /* 6. Observers: Reveal Milestones, Track Active Level HUD & ResizeObserver */
  var stageResizeObs = null;

  function setupVerticalRoadInteractions() {
    var stage = document.querySelector(".sdc-road-stage");
    if (!stage) {
      activeVerticalSpine = null;
      return;
    }

    var milestones = stage.querySelectorAll(".sdc-milestone");
    if ("IntersectionObserver" in window && !isReducedMotion()) {
      var revealObs = new IntersectionObserver(
        function (entries) {
          for (var i = 0; i < entries.length; i += 1) {
            if (entries[i].isIntersecting) {
              entries[i].target.classList.add("is-visible");
              revealObs.unobserve(entries[i].target);
            }
          }
        },
        { threshold: 0.08, rootMargin: "0px 0px -30px 0px" }
      );
      for (var m = 0; m < milestones.length; m += 1) {
        revealObs.observe(milestones[m]);
      }
    } else {
      for (var m2 = 0; m2 < milestones.length; m2 += 1) {
        milestones[m2].classList.add("is-visible");
      }
    }

    /* Sticky Level HUD click & scroll active highlight */
    var hudPills = document.querySelectorAll(".sdc-level-pill[data-level-jump]");
    for (var h = 0; h < hudPills.length; h += 1) {
      if (!hudPills[h].dataset.sdcBound) {
        hudPills[h].dataset.sdcBound = "1";
        hudPills[h].addEventListener("click", function (ev) {
          var slug = ev.currentTarget.dataset.levelJump || "";
          var target = document.getElementById("road-" + slug);
          if (target) {
            var y = target.getBoundingClientRect().top + window.scrollY - 140;
            window.scrollTo({ top: Math.max(0, y), behavior: isReducedMotion() ? "auto" : "smooth" });
          }
        });
      }
    }

    var banners = stage.querySelectorAll(".sdc-level-banner[data-level-slug]");
    if ("IntersectionObserver" in window && banners.length) {
      var hudObs = new IntersectionObserver(
        function (entries) {
          for (var i = 0; i < entries.length; i += 1) {
            if (entries[i].isIntersecting) {
              var activeSlug = entries[i].target.dataset.levelSlug || "";
              for (var p = 0; p < hudPills.length; p += 1) {
                hudPills[p].classList.toggle("is-active", hudPills[p].dataset.levelJump === activeSlug);
              }
            }
          }
        },
        { rootMargin: "-25% 0px -55% 0px" }
      );
      for (var b = 0; b < banners.length; b += 1) {
        hudObs.observe(banners[b]);
      }
    }

    if ("ResizeObserver" in window) {
      if (stageResizeObs) stageResizeObs.disconnect();
      stageResizeObs = new ResizeObserver(function () {
        drawVerticalRoad();
      });
      stageResizeObs.observe(stage);
    }

    window.requestAnimationFrame(drawVerticalRoad);
  }

  /* 7. Horizontal WideRoad Playground on Landing Page (Safe DOM Construction) */
  function setupHorizontalPlayground() {
    var shell = document.querySelector(".sdc-hroad-shell");
    var catalogEl = document.getElementById("sdc-road-catalog");
    if (!shell || !catalogEl) return;

    var catalog = null;
    try {
      catalog = JSON.parse(catalogEl.textContent || "");
    } catch (_err) {
      return;
    }
    if (!catalog || typeof catalog !== "object") return;

    var tabs = shell.querySelectorAll(".sdc-hroad-tab[data-hroad-track]");
    var viewport = shell.querySelector(".sdc-hroad-viewport");
    var canvas = shell.querySelector(".sdc-hroad-canvas");
    var titleEl = shell.querySelector(".sdc-hroad-title");
    var openFullEl = shell.querySelector(".sdc-hroad-open-full");

    function renderTrack(slug) {
      var track = catalog[slug];
      if (!track || !canvas) return;

      for (var t = 0; t < tabs.length; t += 1) {
        tabs[t].classList.toggle("is-active", tabs[t].dataset.hroadTrack === slug);
      }
      if (titleEl) titleEl.textContent = track.title;
      if (openFullEl) openFullEl.setAttribute("href", track.url);

      while (canvas.firstChild) {
        canvas.removeChild(canvas.firstChild);
      }

      var items = track.items || [];
      var stepX = 216;
      var padX = 128;
      var width = Math.max(920, padX * 2 + Math.max(0, items.length - 1) * stepX);
      var height = 310;
      canvas.style.width = width + "px";
      canvas.style.height = height + "px";

      var svg = svgEl("svg", {
        class: "sdc-hroad-svg",
        viewBox: "0 0 " + width + " " + height,
        width: String(width),
        height: String(height),
        "aria-hidden": "true"
      });

      var state = window.SDCProgress ? window.SDCProgress.loadState() : { completed: {} };
      var pts = [];
      for (var i = 0; i < items.length; i += 1) {
        var x = padX + i * stepX;
        var y = 155 + (i % 2 === 0 ? -42 : 42);
        pts.push({
          x: x,
          y: y,
          lvl: items[i].level || 1,
          done: Boolean(state.completed && state.completed[items[i].id])
        });
      }

      var fullD = pts.length ? "M " + pts[0].x + " " + pts[0].y : "";
      for (var k = 1; k < pts.length; k += 1) {
        var p0 = pts[k - 1];
        var p1 = pts[k];
        var midX = (p0.x + p1.x) / 2;
        var segD =
          "M " + p0.x + " " + p0.y +
          " C " + midX + " " + p0.y + ", " + midX + " " + p1.y + ", " + p1.x + " " + p1.y;
        fullD += " C " + midX + " " + p0.y + ", " + midX + " " + p1.y + ", " + p1.x + " " + p1.y;

        svg.appendChild(
          svgEl("path", {
            d: segD,
            fill: "none",
            stroke: LEVEL_COLORS[p1.lvl] || LEVEL_COLORS[1],
            "stroke-width": "22",
            "stroke-linecap": "round"
          })
        );
      }

      var dash = svgEl("path", {
        d: fullD,
        fill: "none",
        stroke: "rgba(255, 255, 255, 0.78)",
        "stroke-width": "2.2",
        "stroke-dasharray": "9 10",
        "stroke-linecap": "round"
      });
      svg.appendChild(dash);

      var hSpine = svgEl("path", { d: fullD, fill: "none", stroke: "none" });
      var hBeacon = svgEl("circle", {
        cx: pts.length ? String(pts[0].x) : "0",
        cy: pts.length ? String(pts[0].y) : "0",
        r: "6",
        fill: "#B8F27C",
        stroke: "#03120E",
        "stroke-width": "2"
      });
      svg.appendChild(hSpine);
      svg.appendChild(hBeacon);
      canvas.appendChild(svg);

      /* Render nodes safely with DOM creation (zero innerHTML) */
      for (var idx = 0; idx < items.length; idx += 1) {
        var item = items[idx];
        var p = pts[idx];
        var nodeWrap = htmlEl(
          "div",
          "sdc-hroad-node " + (idx % 2 === 0 ? "sdc-hroad-node--bottom" : "sdc-hroad-node--top")
        );
        nodeWrap.style.left = p.x + "px";
        nodeWrap.style.top = p.y + "px";

        var pinWrap = htmlEl("div", "sdc-node-anchor sdc-pin-ring--sm");
        pinWrap.setAttribute("data-sdc-unit-ring", item.id);

        var ringSvg = svgEl("svg", { class: "sdc-pin-ring sdc-pin-ring--sm", viewBox: "0 0 58 58", "aria-hidden": "true" });
        ringSvg.appendChild(svgEl("circle", { class: "sdc-pin-ring-bg", cx: "29", cy: "29", r: "26" }));
        ringSvg.appendChild(svgEl("circle", { class: "sdc-pin-ring-fg", cx: "29", cy: "29", r: "26", "data-ring-circ": "163.36" }));
        pinWrap.appendChild(ringSvg);

        var pinBtn = htmlEl(
          "button",
          "sdc-node-pin sdc-node-pin--sm" + (item.kind === "project" ? " is-project" : "")
        );
        pinBtn.type = "button";
        pinBtn.setAttribute("data-sdc-quick", item.id);
        pinBtn.setAttribute("title", "تعليم/إلغاء إكمال الوحدة");
        if (item.kind === "project") {
          var flagSvg = svgEl("svg", { class: "sdc-svg-icon", viewBox: "0 0 24 24", fill: "currentColor", "aria-hidden": "true" });
          flagSvg.appendChild(svgEl("path", { d: "M5 3v18h2v-7h10l-2-4 2-4H7V3H5z" }));
          pinBtn.appendChild(flagSvg);
        } else {
          pinBtn.textContent = String(item.num).padStart(2, "0");
        }
        pinWrap.appendChild(pinBtn);
        nodeWrap.appendChild(pinWrap);

        var miniCard = htmlEl("div", "sdc-hroad-mini-card");
        miniCard.setAttribute("dir", "rtl");
        var link = htmlEl("a", "sdc-hroad-mini-title", item.title_ar);
        link.setAttribute("href", item.url);
        miniCard.appendChild(link);

        var foot = htmlEl("div", "sdc-hroad-mini-foot");
        var pctPill = htmlEl("span", "sdc-pct-pill", "0%");
        pctPill.setAttribute("data-sdc-unit", item.id);
        foot.appendChild(pctPill);

        if (item.colab) {
          var colabLink = htmlEl("a", "sdc-colab-pill", "Colab");
          colabLink.setAttribute("href", item.colab);
          colabLink.setAttribute("target", "_blank");
          colabLink.setAttribute("rel", "noopener");
          foot.appendChild(colabLink);
        }
        miniCard.appendChild(foot);
        nodeWrap.appendChild(miniCard);
        canvas.appendChild(nodeWrap);
      }

      if (viewport) {
        viewport.scrollLeft = 0;
        viewport._sdcDash = dash;
        viewport._sdcSpine = hSpine;
        viewport._sdcBeacon = hBeacon;
      }

      if (window.SDCProgress && typeof window.SDCProgress.refresh === "function") {
        window.SDCProgress.refresh();
      }
    }

    for (var b = 0; b < tabs.length; b += 1) {
      if (!tabs[b].dataset.sdcBound) {
        tabs[b].dataset.sdcBound = "1";
        tabs[b].addEventListener("click", function (ev) {
          renderTrack(ev.currentTarget.dataset.hroadTrack || "01-ai-engineering");
        });
      }
    }

    if (viewport && !viewport.dataset.sdcHScrollBound) {
      viewport.dataset.sdcHScrollBound = "1";
      viewport.addEventListener("scroll", function () {
        var maxH = Math.max(1, viewport.scrollWidth - viewport.clientWidth);
        var ratio = Math.max(0, Math.min(1, viewport.scrollLeft / maxH));
        if (viewport._sdcDash && !isReducedMotion()) {
          viewport._sdcDash.style.strokeDashoffset = String(-((viewport.scrollLeft * 0.4) % 38));
        }
        if (viewport._sdcSpine && viewport._sdcBeacon) {
          try {
            var totalL = viewport._sdcSpine.getTotalLength();
            var pt = viewport._sdcSpine.getPointAtLength(ratio * totalL);
            viewport._sdcBeacon.setAttribute("cx", pt.x.toFixed(1));
            viewport._sdcBeacon.setAttribute("cy", pt.y.toFixed(1));
          } catch (_err) {
            // ignore
          }
        }
      });

      /* Drag-to-scroll support */
      var isDown = false;
      var startX = 0;
      var startLeft = 0;
      viewport.addEventListener("mousedown", function (ev) {
        if (ev.target.closest("a, button")) return;
        isDown = true;
        startX = ev.pageX;
        startLeft = viewport.scrollLeft;
        viewport.classList.add("is-dragging");
      });
      window.addEventListener("mouseup", function () {
        isDown = false;
        viewport.classList.remove("is-dragging");
      });
      viewport.addEventListener("mousemove", function (ev) {
        if (!isDown) return;
        ev.preventDefault();
        viewport.scrollLeft = startLeft - (ev.pageX - startX);
      });
    }

    var glideBtns = shell.querySelectorAll(".sdc-icon-btn[data-hglide]");
    for (var g = 0; g < glideBtns.length; g += 1) {
      if (!glideBtns[g].dataset.sdcBound) {
        glideBtns[g].dataset.sdcBound = "1";
        glideBtns[g].addEventListener("click", function (ev) {
          if (!viewport) return;
          var delta = parseInt(ev.currentTarget.dataset.hglide || "0", 10);
          viewport.scrollBy({ left: delta, behavior: isReducedMotion() ? "auto" : "smooth" });
        });
      }
    }

    var defaultSlug = shell.dataset.sdcDefaultTrack || "01-ai-engineering";
    if (!canvas.dataset.sdcInitialized) {
      canvas.dataset.sdcInitialized = "1";
      renderTrack(defaultSlug);
    }
  }

  /* Global Scroll + Resize + Progress Event Wiring */
  if (!window._sdcRoadGlobalBound) {
    window._sdcRoadGlobalBound = true;

    window.addEventListener(
      "scroll",
      function () {
        if (scrollState.rafPending) return;
        scrollState.rafPending = true;
        window.requestAnimationFrame(function () {
          scrollState.rafPending = false;
          updateReadProgressBar();
          syncVerticalScrollVisuals(false);
        });
      },
      { passive: true }
    );

    window.addEventListener("resize", function () {
      drawVerticalRoad();
    });

    window.addEventListener("sdc:progress-changed", function (ev) {
      if (ev.detail && ev.detail.becameComplete && ev.detail.sourceEl) {
        burstConfetti(ev.detail.sourceEl);
      }
      drawVerticalRoad();
    });
  }

  function initRoadUI() {
    ensureReadProgressBar();
    bindAmbientEffects();
    setupClassicViewAndSwitcher();
    setupVerticalRoadInteractions();
    setupHorizontalPlayground();
  }

  if (typeof document$ !== "undefined" && document$ && typeof document$.subscribe === "function") {
    document$.subscribe(initRoadUI);
  } else {
    document.addEventListener("DOMContentLoaded", initRoadUI);
  }
})();
