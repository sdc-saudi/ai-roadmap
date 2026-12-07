/* SDC AI Roadmap — Granular 0%->33%->67%->100% Progress Store, SVG Rings & Interactive Portal */
(function () {
  "use strict";

  var STORAGE_KEY = "sdc_ai_roadmap_progress_v1";
  var STEP_KEYS = ["read", "lab", "hw"];
  var toastTimer = null;

  function todayDate() {
    return new Date().toISOString().slice(0, 10);
  }

  function sanitizeDate(val) {
    if (typeof val === "string" && /^\d{4}-\d{2}-\d{2}$/.test(val)) {
      return val;
    }
    return todayDate();
  }

  function emptyState() {
    return { version: 1, completed: {}, steps: {}, lastUpdated: "" };
  }

  function loadState() {
    try {
      var raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) {
        return emptyState();
      }
      var parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object") {
        return emptyState();
      }
      var completed =
        parsed.completed && typeof parsed.completed === "object" && !Array.isArray(parsed.completed)
          ? parsed.completed
          : {};
      var steps =
        parsed.steps && typeof parsed.steps === "object" && !Array.isArray(parsed.steps)
          ? parsed.steps
          : {};
      return {
        version: 1,
        completed: completed,
        steps: steps,
        lastUpdated: typeof parsed.lastUpdated === "string" ? parsed.lastUpdated : ""
      };
    } catch (_err) {
      return emptyState();
    }
  }

  function saveState(state) {
    state.lastUpdated = new Date().toISOString();
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch (_err) {
      showToast("تعذر الحفظ المحلي في المتصفح (تحقق من وضع التصفح الخاص)");
    }
  }

  function showToast(message) {
    var toast = document.getElementById("sdc-toast");
    if (!toast) {
      toast = document.createElement("div");
      toast.id = "sdc-toast";
      toast.className = "sdc-toast";
      toast.setAttribute("role", "status");
      toast.setAttribute("aria-live", "polite");
      document.body.appendChild(toast);
    }
    toast.textContent = message;
    toast.classList.add("is-visible");
    if (toastTimer) {
      window.clearTimeout(toastTimer);
    }
    toastTimer = window.setTimeout(function () {
      toast.classList.remove("is-visible");
    }, 2200);
  }

  function getSteps(state, unitId) {
    if (state.completed && state.completed[unitId]) {
      return { read: true, lab: true, hw: true };
    }
    var rec = state.steps && state.steps[unitId];
    if (!rec || typeof rec !== "object") {
      return { read: false, lab: false, hw: false };
    }
    return {
      read: Boolean(rec.read),
      lab: Boolean(rec.lab),
      hw: Boolean(rec.hw)
    };
  }

  function unitPct(state, unitId) {
    if (state.completed && state.completed[unitId]) {
      return 100;
    }
    var st = getSteps(state, unitId);
    var count = (st.read ? 1 : 0) + (st.lab ? 1 : 0) + (st.hw ? 1 : 0);
    if (count >= 3) return 100;
    if (count === 2) return 67;
    if (count === 1) return 33;
    return 0;
  }

  function setDone(state, unitId, done) {
    if (!state.completed) state.completed = {};
    if (!state.steps) state.steps = {};
    if (done) {
      if (!state.completed[unitId]) {
        state.completed[unitId] = todayDate();
      }
      state.steps[unitId] = { read: true, lab: true, hw: true };
    } else {
      delete state.completed[unitId];
      delete state.steps[unitId];
    }
  }

  function emitChange(unitId, becameComplete, sourceEl) {
    try {
      window.dispatchEvent(
        new CustomEvent("sdc:progress-changed", {
          detail: {
            unitId: unitId || "",
            becameComplete: Boolean(becameComplete),
            sourceEl: sourceEl || null
          }
        })
      );
    } catch (_err) {
      // CustomEvent fallback ignored
    }
  }

  function toggleStep(unitId, stepKey, sourceEl) {
    if (STEP_KEYS.indexOf(stepKey) === -1) {
      return;
    }
    var state = loadState();
    var wasComplete = unitPct(state, unitId) === 100;
    var st = getSteps(state, unitId);
    st[stepKey] = !st[stepKey];
    if (!state.steps) state.steps = {};
    if (!state.completed) state.completed = {};

    if (st.read && st.lab && st.hw) {
      state.completed[unitId] = state.completed[unitId] || todayDate();
      state.steps[unitId] = st;
    } else {
      delete state.completed[unitId];
      if (!st.read && !st.lab && !st.hw) {
        delete state.steps[unitId];
      } else {
        state.steps[unitId] = st;
      }
    }
    var nowPct = unitPct(state, unitId);
    saveState(state);
    initAll();
    emitChange(unitId, !wasComplete && nowPct === 100, sourceEl);
    showToast("نسبة إنجاز الوحدة الآن: " + nowPct + "%");
  }

  function toggleComplete(unitId, sourceEl) {
    var state = loadState();
    var nextDone = !(state.completed && state.completed[unitId]);
    setDone(state, unitId, nextDone);
    saveState(state);
    initAll();
    emitChange(unitId, nextDone, sourceEl);
    showToast(nextDone ? "أحسنت! تم إكمال الوحدة 100%" : "تم إلغاء علامة الإكمال");
  }

  function countPrefix(completedMap, prefix) {
    var count = 0;
    var keys = Object.keys(completedMap || {});
    for (var i = 0; i < keys.length; i += 1) {
      if (keys[i].indexOf(prefix) === 0 && completedMap[keys[i]]) {
        count += 1;
      }
    }
    return count;
  }

  function pct(done, total) {
    if (!total) {
      return 0;
    }
    return Math.round((done / total) * 100);
  }

  function parseJsonScript(id) {
    var el = document.getElementById(id);
    if (!el) {
      return null;
    }
    try {
      return JSON.parse(el.textContent || "");
    } catch (_err) {
      return null;
    }
  }

  function setRingValue(container, pctVal, labelOverride) {
    if (!container) {
      return;
    }
    var clamped = Math.max(0, Math.min(100, Math.round(pctVal)));
    container.setAttribute("data-pct", String(clamped));
    var fg = container.querySelector(".sdc-ring-fg, .sdc-pin-ring-fg");
    if (fg) {
      var circ = parseFloat(fg.getAttribute("data-ring-circ") || "113.1");
      fg.style.strokeDashoffset = (circ * (1 - clamped / 100)).toFixed(2);
    }
    var lbl = container.querySelector(".sdc-ring-label");
    if (lbl) {
      lbl.textContent = labelOverride !== undefined ? labelOverride : clamped + "%";
    }
  }

  /* Hydrate all inline unit widgets (unit bar, WideRoad cards, pins, horizontal playground nodes) */
  function hydrateUnits(state) {
    var stepButtons = document.querySelectorAll(".sdc-step-pill[data-sdc-unit][data-step]");
    for (var s = 0; s < stepButtons.length; s += 1) {
      var btn = stepButtons[s];
      var uid = btn.dataset.sdcUnit || "";
      var key = btn.dataset.step || "";
      var steps = getSteps(state, uid);
      var isOn = Boolean(steps[key]);
      btn.classList.toggle("is-on", isOn);
      btn.setAttribute("aria-pressed", isOn ? "true" : "false");
      if (!btn.dataset.sdcBound) {
        btn.dataset.sdcBound = "1";
        btn.addEventListener("click", function (ev) {
          ev.stopPropagation();
          var target = ev.currentTarget;
          toggleStep(target.dataset.sdcUnit || "", target.dataset.step || "", target);
        });
      }
    }

    var pctPills = document.querySelectorAll(".sdc-pct-pill[data-sdc-unit]");
    for (var p = 0; p < pctPills.length; p += 1) {
      var pEl = pctPills[p];
      var pVal = unitPct(state, pEl.dataset.sdcUnit || "");
      pEl.setAttribute("data-pct", String(pVal));
      pEl.textContent = pVal + "%";
    }

    var ringContainers = document.querySelectorAll("[data-sdc-unit-ring]");
    for (var r = 0; r < ringContainers.length; r += 1) {
      var rEl = ringContainers[r];
      var rPct = unitPct(state, rEl.dataset.sdcUnitRing || "");
      setRingValue(rEl, rPct);
    }

    var quickToggles = document.querySelectorAll(".sdc-unit-toggle[data-sdc-unit], .sdc-mini-btn[data-sdc-quick], .sdc-node-pin[data-sdc-quick]");
    for (var q = 0; q < quickToggles.length; q += 1) {
      var qBtn = quickToggles[q];
      var qUid = qBtn.dataset.sdcUnit || qBtn.dataset.sdcQuick || "";
      var isDone = Boolean(state.completed && state.completed[qUid]);
      qBtn.classList.toggle("is-done", isDone);
      qBtn.setAttribute("aria-pressed", isDone ? "true" : "false");
      if (qBtn.classList.contains("sdc-unit-toggle")) {
        qBtn.textContent = isDone ? "✓ مكتمل 100%" : "☐ إكمال 100%";
      } else if (qBtn.classList.contains("sdc-mini-btn")) {
        qBtn.textContent = isDone ? "✓ مكتمل" : "☐ إكمال";
      }
      if (!qBtn.dataset.sdcBound) {
        qBtn.dataset.sdcBound = "1";
        qBtn.addEventListener("click", function (ev) {
          ev.stopPropagation();
          var target = ev.currentTarget;
          toggleComplete(target.dataset.sdcUnit || target.dataset.sdcQuick || "", target);
        });
      }
    }

    var cards = document.querySelectorAll(".sdc-road-card[data-sdc-unit], .sdc-milestone[data-sdc-unit]");
    for (var c = 0; c < cards.length; c += 1) {
      var cEl = cards[c];
      cEl.setAttribute("data-pct", String(unitPct(state, cEl.dataset.sdcUnit || "")));
    }

    /* Update unit bar track counter */
    var unitBar = document.querySelector(".sdc-unit-bar[data-sdc-unit]");
    if (unitBar) {
      var tKey = unitBar.dataset.sdcTrack || "";
      var tTot = parseInt(unitBar.dataset.sdcTrackTotal || "0", 10);
      var countEl = unitBar.querySelector(".sdc-unit-track-count");
      if (countEl && tTot > 0) {
        var doneInTr = countPrefix(state.completed, tKey + "/");
        countEl.textContent = "تقدّم المسار: " + doneInTr + " / " + tTot + " (" + pct(doneInTr, tTot) + "%)";
      }
    }
  }

  /* Hydrate Landing Page (Aurora Hero HUD Rings, Track Spotlight Cards, Playground Tab Rings) */
  function hydrateLanding(state) {
    var hero = document.querySelector(".sdc-hero");
    if (!hero) {
      return;
    }
    var curriculum = parseJsonScript("sdc-curriculum-data");
    var units = curriculum && Array.isArray(curriculum.units) ? curriculum.units : [];
    var totalUnits = units.length || 201;

    var totalDone = 0;
    var nextUnit = null;
    for (var i = 0; i < units.length; i += 1) {
      if (state.completed && state.completed[units[i].id]) {
        totalDone += 1;
      } else if (!nextUnit) {
        nextUnit = units[i];
      }
    }
    var overallPct = pct(totalDone, totalUnits);

    setRingValue(document.getElementById("sdc-hero-ring"), overallPct);
    var heroRatio = document.getElementById("sdc-hero-ratio");
    if (heroRatio) {
      heroRatio.textContent = totalDone + " / " + totalUnits + " وحدة ومشروع";
    }

    var continueBtn = document.getElementById("sdc-continue-btn");
    var nextTitleEl = document.getElementById("sdc-hero-next-title");
    var nextLinkEl = document.getElementById("sdc-hero-next-link");
    if (nextUnit) {
      if (continueBtn) {
        continueBtn.setAttribute("href", nextUnit.url);
        var lblSpan = continueBtn.querySelector("span");
        var ctaTxt = totalDone === 0 ? "ابدأ رحلتك الآن" : "أكمل من حيث توقفت";
        if (lblSpan) lblSpan.textContent = ctaTxt;
        else continueBtn.textContent = ctaTxt;
      }
      if (nextTitleEl) nextTitleEl.textContent = nextUnit.title;
      if (nextLinkEl) nextLinkEl.setAttribute("href", nextUnit.url);
    } else {
      if (continueBtn) {
        continueBtn.setAttribute("href", "PROGRESS-TRACKER/");
        var lblSpanDone = continueBtn.querySelector("span");
        if (lblSpanDone) lblSpanDone.textContent = "أنجزت 100% — عرض السجل";
      }
      if (nextTitleEl) nextTitleEl.textContent = "اكتملت الخريطة بالكامل!";
      if (nextLinkEl) nextLinkEl.setAttribute("href", "PROGRESS-TRACKER/");
    }

    /* Update playground tab circular rings */
    var tabRings = document.querySelectorAll("[data-sdc-tab-ring]");
    for (var tr = 0; tr < tabRings.length; tr += 1) {
      var slug = tabRings[tr].dataset.sdcTabRing || "";
      var tTotal = parseInt(tabRings[tr].dataset.sdcTabTotal || "0", 10);
      var tDone = countPrefix(state.completed, slug + "/");
      setRingValue(tabRings[tr], pct(tDone, tTotal), "");
    }

    /* Update 8-track spotlight cards */
    var cards = document.querySelectorAll(".sdc-track-card[data-sdc-track]");
    for (var c = 0; c < cards.length; c += 1) {
      var card = cards[c];
      var trSlug = card.dataset.sdcTrack || "";
      var trTot = parseInt(card.dataset.sdcTotal || "0", 10);
      var trDone = countPrefix(state.completed, trSlug + "/");
      var trPct = pct(trDone, trTot);
      setRingValue(card.querySelector(".sdc-ring"), trPct);
      var cardRatio = card.querySelector(".sdc-card-prog-text");
      if (cardRatio) {
        cardRatio.textContent = trDone + " / " + trTot;
      }

      var lvlJson = card.dataset.sdcLevels || "";
      if (lvlJson) {
        try {
          var lvlArr = JSON.parse(lvlJson);
          var segFills = card.querySelectorAll(".sdc-level-seg-fill");
          for (var l = 0; l < lvlArr.length && l < segFills.length; l += 1) {
            var ids = lvlArr[l] || [];
            var lDone = 0;
            for (var k = 0; k < ids.length; k += 1) {
              if (state.completed && state.completed[ids[k]]) lDone += 1;
            }
            segFills[l].style.width = pct(lDone, ids.length) + "%";
          }
        } catch (_err) {
          // ignore
        }
      }
    }

    /* Category & search filters */
    var filterBtns = document.querySelectorAll(".sdc-filter-bar .sdc-pill[data-filter]");
    var searchBox = document.getElementById("sdc-landing-search");
    var activeFilter = "all";

    function applyTrackFilters() {
      var query = searchBox ? searchBox.value.trim().toLowerCase() : "";
      for (var i = 0; i < cards.length; i += 1) {
        var cat = cards[i].dataset.sdcCategory || "";
        var hay = (cards[i].dataset.sdcSearch || "").toLowerCase();
        var catMatch = activeFilter === "all" || cat === activeFilter;
        var qMatch = !query || hay.indexOf(query) !== -1;
        cards[i].classList.toggle("is-hidden", !(catMatch && qMatch));
      }
    }

    for (var b = 0; b < filterBtns.length; b += 1) {
      if (!filterBtns[b].dataset.sdcBound) {
        filterBtns[b].dataset.sdcBound = "1";
        filterBtns[b].addEventListener("click", function (ev) {
          var btn = ev.currentTarget;
          activeFilter = btn.dataset.filter || "all";
          for (var k = 0; k < filterBtns.length; k += 1) {
            filterBtns[k].classList.toggle("is-active", filterBtns[k] === btn);
          }
          applyTrackFilters();
        });
      }
    }
    if (searchBox && !searchBox.dataset.sdcBound) {
      searchBox.dataset.sdcBound = "1";
      searchBox.addEventListener("input", applyTrackFilters);
    }
  }

  /* Hydrate Vertical WideRoad Track Hero, Sticky HUD, Level Banners & Finish Line */
  function hydrateRoadShell(state) {
    var shell = document.querySelector(".sdc-road-shell");
    if (!shell) {
      return;
    }
    var trackSlug = shell.dataset.sdcRoadTrack || "";
    var total = parseInt(shell.dataset.sdcRoadTotal || "0", 10);
    var done = countPrefix(state.completed, trackSlug + "/");
    var roadPct = pct(done, total);

    setRingValue(shell.querySelector(".sdc-road-hero-ringbox .sdc-ring"), roadPct);
    var countEl = shell.querySelector(".sdc-road-hero-count");
    if (countEl) {
      countEl.textContent = done + " / " + total + " مكتملة";
    }

    var banners = shell.querySelectorAll(".sdc-level-banner[data-level-slug]");
    var hudPills = shell.querySelectorAll(".sdc-level-pill[data-level-jump]");
    var heroSegs = shell.querySelectorAll(".sdc-road-hero .sdc-level-seg-fill");

    for (var i = 0; i < banners.length; i += 1) {
      var banner = banners[i];
      var lSlug = banner.dataset.levelSlug || "";
      var idsAttr = banner.dataset.levelIds || "[]";
      var ids = [];
      try {
        ids = JSON.parse(idsAttr);
      } catch (_err) {
        ids = [];
      }
      var lDone = 0;
      for (var k = 0; k < ids.length; k += 1) {
        if (state.completed && state.completed[ids[k]]) lDone += 1;
      }
      var lProg = banner.querySelector(".sdc-level-banner-prog");
      if (lProg) {
        lProg.textContent = lDone + " / " + ids.length;
      }
      if (heroSegs[i]) {
        heroSegs[i].style.width = pct(lDone, ids.length) + "%";
      }
      for (var h = 0; h < hudPills.length; h += 1) {
        if (hudPills[h].dataset.levelJump === lSlug) {
          var hc = hudPills[h].querySelector(".sdc-level-pill-count");
          if (hc) hc.textContent = lDone + "/" + ids.length;
        }
      }
    }

    var finishBanner = shell.querySelector(".sdc-finish-banner");
    if (finishBanner) {
      finishBanner.classList.toggle("is-complete", total > 0 && done === total);
      var fTxt = finishBanner.querySelector(".sdc-finish-text");
      if (fTxt) {
        fTxt.textContent =
          total > 0 && done === total
            ? "تهانينا! أكملت هذا المسار بنسبة 100%"
            : "خط النهاية — أنجزت " + done + " من أصل " + total + " محطة ومشروع";
      }
    }
  }

  /* Hydrate Interactive Progress Tracker Page */
  function hydrateTracker(state) {
    var root = document.querySelector(".sdc-tracker");
    if (!root) {
      return;
    }
    var validList = parseJsonScript("sdc-tracker-ids");
    var validSet = {};
    if (Array.isArray(validList)) {
      for (var v = 0; v < validList.length; v += 1) {
        validSet[validList[v]] = true;
      }
    }

    var activeStatus = "all";
    var activeTrack = "all";
    var trackSelect = document.getElementById("sdc-tracker-track-filter");
    var searchInput = document.getElementById("sdc-tracker-search");
    var statusBtns = root.querySelectorAll(".sdc-pill[data-status]");
    var miniCards = root.querySelectorAll(".sdc-tracker-mini[data-track-jump]");

    function applyRowFilters() {
      var q = searchInput ? searchInput.value.trim().toLowerCase() : "";
      var accs = root.querySelectorAll(".sdc-acc[data-sdc-group]");
      for (var a = 0; a < accs.length; a += 1) {
        var groupSlug = accs[a].dataset.sdcGroup || "";
        var groupMatch = activeTrack === "all" || activeTrack === groupSlug;
        accs[a].classList.toggle("is-hidden", !groupMatch);
        if (!groupMatch) continue;
        var rows = accs[a].querySelectorAll(".sdc-unit-row[data-sdc-unit]");
        var visibleInGroup = 0;
        for (var r = 0; r < rows.length; r += 1) {
          var isDone = rows[r].classList.contains("is-done");
          var statusMatch =
            activeStatus === "all" ||
            (activeStatus === "done" && isDone) ||
            (activeStatus === "todo" && !isDone);
          var hay = (rows[r].dataset.sdcSearch || "").toLowerCase();
          var qMatch = !q || hay.indexOf(q) !== -1;
          var show = statusMatch && qMatch;
          rows[r].classList.toggle("is-hidden", !show);
          if (show) visibleInGroup += 1;
        }
        if (q && visibleInGroup > 0) accs[a].open = true;
      }
    }

    function paintTracker() {
      var cur = loadState();
      var allRows = root.querySelectorAll(".sdc-unit-row[data-sdc-unit]");
      var totalAll = allRows.length;
      var doneAll = 0;
      var szTotal = 0;
      var szDone = 0;
      var stTotal = 0;
      var stDone = 0;
      var prTotal = 0;
      var prDone = 0;

      for (var i = 0; i < allRows.length; i += 1) {
        var row = allRows[i];
        var uid = row.dataset.sdcUnit || "";
        var kind = row.dataset.sdcKind || "";
        var uPct = unitPct(cur, uid);
        var doneDate = cur.completed && cur.completed[uid];
        var isDone = uPct === 100;

        if (isDone) doneAll += 1;
        if (kind === "sz") {
          szTotal += 1;
          if (isDone) szDone += 1;
        } else if (kind === "project") {
          prTotal += 1;
          if (isDone) prDone += 1;
        } else {
          stTotal += 1;
          if (isDone) stDone += 1;
        }

        row.classList.toggle("is-done", isDone);
        var cb = row.querySelector(".sdc-check");
        if (cb) {
          cb.checked = isDone;
          cb.indeterminate = uPct > 0 && uPct < 100;
        }
        var dateEl = row.querySelector(".sdc-done-date");
        if (dateEl) dateEl.textContent = isDone && doneDate ? doneDate : "";
        var rowPct = row.querySelector(".sdc-pct-pill");
        if (rowPct) {
          rowPct.setAttribute("data-pct", String(uPct));
          rowPct.textContent = uPct + "%";
        }
      }

      var kpiPairs = [
        ["sdc-kpi-all", doneAll, totalAll],
        ["sdc-kpi-sz", szDone, szTotal],
        ["sdc-kpi-st", stDone, stTotal],
        ["sdc-kpi-pr", prDone, prTotal]
      ];
      for (var k = 0; k < kpiPairs.length; k += 1) {
        var baseId = kpiPairs[k][0];
        var dVal = kpiPairs[k][1];
        var tVal = kpiPairs[k][2];
        var pVal = pct(dVal, tVal);
        var vEl = document.getElementById(baseId + "-val");
        var fEl = document.getElementById(baseId + "-fill");
        var ringEl = document.getElementById(baseId + "-ring");
        if (vEl) vEl.textContent = dVal + " / " + tVal;
        if (fEl) fEl.style.width = pVal + "%";
        if (ringEl) setRingValue(ringEl, pVal);
      }

      var accs = root.querySelectorAll(".sdc-acc[data-sdc-group]");
      for (var a = 0; a < accs.length; a += 1) {
        var gTotal = accs[a].querySelectorAll(".sdc-unit-row[data-sdc-unit]").length;
        var gDone = accs[a].querySelectorAll(".sdc-unit-row.is-done").length;
        var gEl = accs[a].querySelector(".sdc-acc-count");
        if (gEl) gEl.textContent = gDone + " / " + gTotal + " (" + pct(gDone, gTotal) + "%)";
      }

      for (var m = 0; m < miniCards.length; m += 1) {
        var gSlug = miniCards[m].dataset.trackJump || "";
        var targetAcc = root.querySelector('.sdc-acc[data-sdc-group="' + gSlug + '"]');
        var mTotal = targetAcc ? targetAcc.querySelectorAll(".sdc-unit-row[data-sdc-unit]").length : 0;
        var mDone = targetAcc ? targetAcc.querySelectorAll(".sdc-unit-row.is-done").length : 0;
        var mText = miniCards[m].querySelector(".sdc-mini-val");
        var mFill = miniCards[m].querySelector(".sdc-progress-fill");
        if (mText) mText.textContent = mDone + " / " + mTotal;
        if (mFill) mFill.style.width = pct(mDone, mTotal) + "%";
        miniCards[m].classList.toggle("is-selected", activeTrack === gSlug);
      }

      var levelBoxes = root.querySelectorAll(".sdc-level-box");
      for (var lb = 0; lb < levelBoxes.length; lb += 1) {
        var lRows = levelBoxes[lb].querySelectorAll(".sdc-unit-row[data-sdc-unit]");
        var lDone = levelBoxes[lb].querySelectorAll(".sdc-unit-row.is-done").length;
        var lCount = levelBoxes[lb].querySelector(".sdc-level-count");
        var lBtn = levelBoxes[lb].querySelector(".sdc-level-toggle");
        if (lCount) lCount.textContent = lDone + " / " + lRows.length;
        if (lBtn) {
          var allLevelDone = lRows.length > 0 && lDone === lRows.length;
          lBtn.textContent = allLevelDone ? "إلغاء المستوى" : "تحديد المستوى";
          lBtn.dataset.allDone = allLevelDone ? "1" : "0";
        }
      }
      applyRowFilters();
    }

    if (!root.dataset.sdcBound) {
      root.dataset.sdcBound = "1";

      root.addEventListener("change", function (ev) {
        var target = ev.target;
        if (!target || !target.classList.contains("sdc-check")) return;
        var row = target.closest(".sdc-unit-row[data-sdc-unit]");
        if (!row) return;
        var cur = loadState();
        var uid = row.dataset.sdcUnit || "";
        setDone(cur, uid, target.checked);
        saveState(cur);
        paintTracker();
        hydrateSidebar(cur);
        emitChange(uid, target.checked, target);
        showToast(target.checked ? "تم تسجيل الإكمال 100%" : "تم إلغاء علامة الإكمال");
      });

      root.addEventListener("click", function (ev) {
        var lvlBtn = ev.target.closest(".sdc-level-toggle");
        if (!lvlBtn) return;
        var box = lvlBtn.closest(".sdc-level-box");
        if (!box) return;
        var markDone = lvlBtn.dataset.allDone !== "1";
        var cur = loadState();
        var rows = box.querySelectorAll(".sdc-unit-row[data-sdc-unit]");
        for (var i = 0; i < rows.length; i += 1) {
          setDone(cur, rows[i].dataset.sdcUnit || "", markDone);
        }
        saveState(cur);
        paintTracker();
        hydrateSidebar(cur);
        emitChange("", markDone, lvlBtn);
        showToast(markDone ? "تم تحديد كامل المستوى كمكتمل" : "تم إلغاء تحديد المستوى");
      });
    }

    for (var b = 0; b < statusBtns.length; b += 1) {
      if (!statusBtns[b].dataset.sdcBound) {
        statusBtns[b].dataset.sdcBound = "1";
        statusBtns[b].addEventListener("click", function (ev) {
          var btn = ev.currentTarget;
          activeStatus = btn.dataset.status || "all";
          for (var j = 0; j < statusBtns.length; j += 1) {
            statusBtns[j].classList.toggle("is-active", statusBtns[j] === btn);
          }
          applyRowFilters();
        });
      }
    }

    if (trackSelect && !trackSelect.dataset.sdcBound) {
      trackSelect.dataset.sdcBound = "1";
      trackSelect.addEventListener("change", function () {
        activeTrack = trackSelect.value || "all";
        paintTracker();
      });
    }

    if (searchInput && !searchInput.dataset.sdcBound) {
      searchInput.dataset.sdcBound = "1";
      searchInput.addEventListener("input", applyRowFilters);
    }

    for (var m = 0; m < miniCards.length; m += 1) {
      if (!miniCards[m].dataset.sdcBound) {
        miniCards[m].dataset.sdcBound = "1";
        miniCards[m].addEventListener("click", function (ev) {
          var slug = ev.currentTarget.dataset.trackJump || "all";
          activeTrack = activeTrack === slug ? "all" : slug;
          if (trackSelect) trackSelect.value = activeTrack;
          if (activeTrack !== "all") {
            var acc = root.querySelector('.sdc-acc[data-sdc-group="' + activeTrack + '"]');
            if (acc) acc.open = true;
          }
          paintTracker();
        });
      }
    }

    var exportBtn = document.getElementById("sdc-export-json");
    if (exportBtn && !exportBtn.dataset.sdcBound) {
      exportBtn.dataset.sdcBound = "1";
      exportBtn.addEventListener("click", function () {
        var cur = loadState();
        var blob = new Blob([JSON.stringify(cur, null, 2)], { type: "application/json" });
        var url = URL.createObjectURL(blob);
        var link = document.createElement("a");
        link.href = url;
        link.download = "sdc-ai-roadmap-progress.json";
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        URL.revokeObjectURL(url);
        showToast("تم تصدير ملف التقدّم (JSON)");
      });
    }

    var importInput = document.getElementById("sdc-import-json");
    if (importInput && !importInput.dataset.sdcBound) {
      importInput.dataset.sdcBound = "1";
      importInput.addEventListener("change", function () {
        var file = importInput.files && importInput.files[0];
        if (!file) return;
        var reader = new FileReader();
        reader.onload = function () {
          try {
            var parsed = JSON.parse(String(reader.result || ""));
            if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
              showToast("صيغة ملف الاستيراد غير صالحة");
              return;
            }
            var rawCompleted =
              parsed.completed && typeof parsed.completed === "object" && !Array.isArray(parsed.completed)
                ? parsed.completed
                : {};
            var rawSteps =
              parsed.steps && typeof parsed.steps === "object" && !Array.isArray(parsed.steps)
                ? parsed.steps
                : {};
            var hasValidSet = Object.keys(validSet).length > 0;
            var sanitized = emptyState();
            var importedCount = 0;

            var cKeys = Object.keys(rawCompleted);
            for (var i = 0; i < cKeys.length; i += 1) {
              var ck = cKeys[i];
              if (!hasValidSet || validSet[ck]) {
                sanitized.completed[ck] = sanitizeDate(rawCompleted[ck]);
                sanitized.steps[ck] = { read: true, lab: true, hw: true };
                importedCount += 1;
              }
            }

            var sKeys = Object.keys(rawSteps);
            for (var j = 0; j < sKeys.length; j += 1) {
              var sk = sKeys[j];
              if (hasValidSet && !validSet[sk]) continue;
              if (sanitized.completed[sk]) continue;
              var rec = rawSteps[sk];
              if (!rec || typeof rec !== "object" || Array.isArray(rec)) continue;
              var cleanedStep = {
                read: Boolean(rec.read),
                lab: Boolean(rec.lab),
                hw: Boolean(rec.hw)
              };
              if (cleanedStep.read && cleanedStep.lab && cleanedStep.hw) {
                sanitized.completed[sk] = todayDate();
                importedCount += 1;
              }
              if (cleanedStep.read || cleanedStep.lab || cleanedStep.hw) {
                sanitized.steps[sk] = cleanedStep;
              }
            }

            saveState(sanitized);
            paintTracker();
            hydrateSidebar(sanitized);
            emitChange("", true, importInput);
            showToast("تم استيراد التقدّم بنجاح (" + importedCount + " مكتملة)");
          } catch (_err) {
            showToast("تعذّر قراءة ملف JSON");
          }
          importInput.value = "";
        };
        reader.readAsText(file);
      });
    }

    var resetBtn = document.getElementById("sdc-reset-progress");
    if (resetBtn && !resetBtn.dataset.sdcBound) {
      resetBtn.dataset.sdcBound = "1";
      resetBtn.addEventListener("click", function () {
        if (!window.confirm("هل أنت متأكد من تصفير جميع علامات التقدّم المحفوظة في هذا المتصفح؟")) {
          return;
        }
        var empty = emptyState();
        saveState(empty);
        paintTracker();
        hydrateSidebar(empty);
        emitChange("", false, resetBtn);
        showToast("تم تصفير سجل التقدّم");
      });
    }

    paintTracker();
  }

  /* Hydrate Sidebar Completion Indicator */
  function hydrateSidebar(state) {
    var completed = (state && state.completed) || {};
    var links = document.querySelectorAll(".md-nav__link[href]");
    for (var i = 0; i < links.length; i += 1) {
      var href = links[i].getAttribute("href") || "";
      if (!href || href.charAt(0) === "#") {
        links[i].classList.remove("sdc-nav-done");
        continue;
      }
      var resolvedPath = href;
      try {
        resolvedPath = new URL(href, window.location.href).pathname;
      } catch (_err) {
        resolvedPath = href;
      }
      if (/\/(?:assignment|worksheet|starter|examples)\/?$/.test(resolvedPath)) {
        links[i].classList.remove("sdc-nav-done");
        continue;
      }
      var clean = resolvedPath.split("#")[0].replace(/\/index\.html$/, "").replace(/\/$/, "");
      var matched = false;
      var szMatch = clean.match(/\/00-station-zero\/([^/]+)$/);
      if (szMatch && completed["sz/" + szMatch[1]]) {
        matched = true;
      }
      var trMatch = clean.match(/\/tracks\/([^/]+)\/level-[^/]+\/([^/]+)$/);
      if (trMatch && completed[trMatch[1] + "/" + trMatch[2]]) {
        matched = true;
      }
      links[i].classList.toggle("sdc-nav-done", matched);
    }
  }

  function initAll() {
    var state = loadState();
    hydrateUnits(state);
    hydrateLanding(state);
    hydrateRoadShell(state);
    hydrateTracker(state);
    hydrateSidebar(state);
  }

  window.SDCProgress = {
    loadState: loadState,
    saveState: saveState,
    unitPct: unitPct,
    getSteps: getSteps,
    toggleStep: toggleStep,
    toggleComplete: toggleComplete,
    countCompletedPrefix: countPrefix,
    pct: pct,
    setRingValue: setRingValue,
    refresh: initAll
  };

  window.addEventListener("storage", function (ev) {
    if (ev.key === STORAGE_KEY) {
      initAll();
    }
  });

  if (typeof document$ !== "undefined" && document$ && typeof document$.subscribe === "function") {
    document$.subscribe(initAll);
  } else {
    document.addEventListener("DOMContentLoaded", initAll);
  }
})();
