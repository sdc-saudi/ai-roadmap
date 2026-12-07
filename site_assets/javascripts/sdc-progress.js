/* SDC AI Roadmap — Client-Side Progress Tracker & Interactive Portal */
(function () {
  "use strict";

  var STORAGE_KEY = "sdc_ai_roadmap_progress_v1";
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

  function loadState() {
    var empty = { version: 1, completed: {}, lastUpdated: "" };
    try {
      var raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) {
        return empty;
      }
      var parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object" || typeof parsed.completed !== "object" || Array.isArray(parsed.completed)) {
        return empty;
      }
      return {
        version: 1,
        completed: parsed.completed || {},
        lastUpdated: typeof parsed.lastUpdated === "string" ? parsed.lastUpdated : ""
      };
    } catch (_err) {
      return empty;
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

  function setDone(state, unitId, done) {
    if (done) {
      if (!state.completed[unitId]) {
        state.completed[unitId] = todayDate();
      }
    } else {
      delete state.completed[unitId];
    }
  }

  function countPrefix(completedMap, prefix) {
    var count = 0;
    var keys = Object.keys(completedMap);
    for (var i = 0; i < keys.length; i += 1) {
      if (keys[i].indexOf(prefix) === 0) {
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

  /* 1. Inline Unit Completion Bar */
  function hydrateUnitBar(state) {
    var bar = document.querySelector(".sdc-unit-bar[data-sdc-unit]");
    if (!bar) {
      return;
    }
    var unitId = bar.dataset.sdcUnit || "";
    var trackKey = bar.dataset.sdcTrack || "";
    var trackTotal = parseInt(bar.dataset.sdcTrackTotal || "0", 10);
    var toggleBtn = bar.querySelector(".sdc-unit-toggle");
    var countEl = bar.querySelector(".sdc-unit-track-count");

    function paintBar() {
      var currentState = loadState();
      var isDone = Boolean(currentState.completed[unitId]);
      if (toggleBtn) {
        toggleBtn.classList.toggle("is-done", isDone);
        toggleBtn.setAttribute("aria-pressed", isDone ? "true" : "false");
        toggleBtn.textContent = isDone ? "✓ مكتمل في متتبعك" : "☐ تعليم كمكتمل";
      }
      if (countEl && trackTotal > 0) {
        var doneInTrack = countPrefix(currentState.completed, trackKey + "/");
        countEl.textContent = "تقدّم المسار: " + doneInTrack + " / " + trackTotal + " (" + pct(doneInTrack, trackTotal) + "%)";
      }
    }

    if (toggleBtn && !toggleBtn.dataset.sdcBound) {
      toggleBtn.dataset.sdcBound = "1";
      toggleBtn.addEventListener("click", function () {
        var currentState = loadState();
        var nextDone = !Boolean(currentState.completed[unitId]);
        setDone(currentState, unitId, nextDone);
        saveState(currentState);
        paintBar();
        hydrateSidebar(currentState);
        showToast(nextDone ? "تم حفظ إكمال المحطة في متصفحك" : "تم إلغاء علامة الإكمال");
      });
    }
    paintBar();
  }

  /* 2. Custom Landing Page Hydration & Filters */
  function hydrateLanding(state) {
    var hero = document.querySelector(".sdc-hero");
    if (!hero) {
      return;
    }
    var curriculum = parseJsonScript("sdc-curriculum-data");
    var units = curriculum && Array.isArray(curriculum.units) ? curriculum.units : [];
    var totalUnits = units.length || 201;

    function paintLanding() {
      var currentState = loadState();
      var totalDone = 0;
      for (var i = 0; i < units.length; i += 1) {
        if (currentState.completed[units[i].id]) {
          totalDone += 1;
        }
      }
      var overallPct = pct(totalDone, totalUnits);

      var heroText = document.getElementById("sdc-hero-progress-text");
      var heroFill = document.getElementById("sdc-hero-progress-fill");
      if (heroText) {
        heroText.textContent = totalDone + " / " + totalUnits + " (" + overallPct + "%)";
      }
      if (heroFill) {
        heroFill.style.width = overallPct + "%";
      }

      var continueBtn = document.getElementById("sdc-continue-btn");
      if (continueBtn && units.length > 0) {
        var nextUnit = null;
        for (var j = 0; j < units.length; j += 1) {
          if (!currentState.completed[units[j].id]) {
            nextUnit = units[j];
            break;
          }
        }
        if (nextUnit) {
          continueBtn.setAttribute("href", nextUnit.url);
          continueBtn.textContent = totalDone === 0 ? "▶ ابدأ من المحطة الأولى" : "▶ أكمل من حيث توقفت";
          continueBtn.setAttribute("title", nextUnit.title);
        } else {
          continueBtn.setAttribute("href", "PROGRESS-TRACKER/");
          continueBtn.textContent = "🏆 ما شاء الله! أنجزت 100% من الخريطة";
        }
      }

      var szTotal = parseInt(hero.dataset.sdcSzTotal || "10", 10);
      var szDone = countPrefix(currentState.completed, "sz/");
      var szText = document.getElementById("sdc-sz-progress-text");
      var szFill = document.getElementById("sdc-sz-progress-fill");
      if (szText) {
        szText.textContent = szDone + " / " + szTotal + " مكتمل (" + pct(szDone, szTotal) + "%)";
      }
      if (szFill) {
        szFill.style.width = pct(szDone, szTotal) + "%";
      }

      var cards = document.querySelectorAll(".sdc-track-card[data-sdc-track]");
      for (var c = 0; c < cards.length; c += 1) {
        var slug = cards[c].dataset.sdcTrack || "";
        var total = parseInt(cards[c].dataset.sdcTotal || "0", 10);
        var done = countPrefix(currentState.completed, slug + "/");
        var p = pct(done, total);
        var cardText = cards[c].querySelector(".sdc-card-prog-text");
        var cardFill = cards[c].querySelector(".sdc-progress-fill");
        if (cardText) {
          cardText.textContent = done + " / " + total + " (" + p + "%)";
        }
        if (cardFill) {
          cardFill.style.width = p + "%";
        }
      }
    }

    var filterBtns = document.querySelectorAll(".sdc-filter-bar .sdc-pill[data-filter]");
    var searchBox = document.getElementById("sdc-landing-search");
    var activeFilter = "all";

    function applyTrackFilters() {
      var query = searchBox ? searchBox.value.trim().toLowerCase() : "";
      var cards = document.querySelectorAll(".sdc-track-card[data-sdc-track]");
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

    paintLanding();
  }

  /* 3. Interactive Progress Tracker Hydration */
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
        if (!groupMatch) {
          continue;
        }
        var rows = accs[a].querySelectorAll(".sdc-unit-row[data-sdc-unit]");
        var visibleInGroup = 0;
        for (var r = 0; r < rows.length; r += 1) {
          var isDone = rows[r].classList.contains("is-done");
          var statusMatch = activeStatus === "all" || (activeStatus === "done" && isDone) || (activeStatus === "todo" && !isDone);
          var hay = (rows[r].dataset.sdcSearch || "").toLowerCase();
          var qMatch = !q || hay.indexOf(q) !== -1;
          var show = statusMatch && qMatch;
          rows[r].classList.toggle("is-hidden", !show);
          if (show) {
            visibleInGroup += 1;
          }
        }
        if (q && visibleInGroup > 0) {
          accs[a].open = true;
        }
      }
    }

    function paintTracker() {
      var currentState = loadState();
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
        var doneDate = currentState.completed[uid];
        var isDone = Boolean(doneDate);

        if (isDone) {
          doneAll += 1;
        }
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
        }
        var dateEl = row.querySelector(".sdc-done-date");
        if (dateEl) {
          dateEl.textContent = isDone ? doneDate : "";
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
        if (vEl) vEl.textContent = dVal + " / " + tVal + " (" + pVal + "%)";
        if (fEl) fEl.style.width = pVal + "%";
      }

      var accs = root.querySelectorAll(".sdc-acc[data-sdc-group]");
      for (var a = 0; a < accs.length; a += 1) {
        var gTotal = accs[a].querySelectorAll(".sdc-unit-row[data-sdc-unit]").length;
        var gDone = accs[a].querySelectorAll(".sdc-unit-row.is-done").length;
        var gPct = pct(gDone, gTotal);
        var gEl = accs[a].querySelector(".sdc-acc-count");
        if (gEl) gEl.textContent = gDone + " / " + gTotal + " (" + gPct + "%)";
      }

      for (var m = 0; m < miniCards.length; m += 1) {
        var gSlug = miniCards[m].dataset.trackJump || "";
        var targetAcc = root.querySelector('.sdc-acc[data-sdc-group="' + gSlug + '"]');
        var mTotal = targetAcc ? targetAcc.querySelectorAll(".sdc-unit-row[data-sdc-unit]").length : 0;
        var mDone = targetAcc ? targetAcc.querySelectorAll(".sdc-unit-row.is-done").length : 0;
        var mPct = pct(mDone, mTotal);
        var mText = miniCards[m].querySelector(".sdc-mini-val");
        var mFill = miniCards[m].querySelector(".sdc-progress-fill");
        if (mText) mText.textContent = mDone + " / " + mTotal;
        if (mFill) mFill.style.width = mPct + "%";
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
        if (!target || !target.classList.contains("sdc-check")) {
          return;
        }
        var row = target.closest(".sdc-unit-row[data-sdc-unit]");
        if (!row) {
          return;
        }
        var currentState = loadState();
        setDone(currentState, row.dataset.sdcUnit || "", target.checked);
        saveState(currentState);
        paintTracker();
        hydrateSidebar(currentState);
        showToast(target.checked ? "تم تسجيل الإكمال" : "تم إلغاء علامة الإكمال");
      });

      root.addEventListener("click", function (ev) {
        var lvlBtn = ev.target.closest(".sdc-level-toggle");
        if (!lvlBtn) {
          return;
        }
        var box = lvlBtn.closest(".sdc-level-box");
        if (!box) {
          return;
        }
        var markDone = lvlBtn.dataset.allDone !== "1";
        var currentState = loadState();
        var rows = box.querySelectorAll(".sdc-unit-row[data-sdc-unit]");
        for (var i = 0; i < rows.length; i += 1) {
          setDone(currentState, rows[i].dataset.sdcUnit || "", markDone);
        }
        saveState(currentState);
        paintTracker();
        hydrateSidebar(currentState);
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
          if (trackSelect) {
            trackSelect.value = activeTrack;
          }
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
        var currentState = loadState();
        var blob = new Blob([JSON.stringify(currentState, null, 2)], { type: "application/json" });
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
        if (!file) {
          return;
        }
        var reader = new FileReader();
        reader.onload = function () {
          try {
            var parsed = JSON.parse(String(reader.result || ""));
            if (!parsed || typeof parsed !== "object" || !parsed.completed || typeof parsed.completed !== "object" || Array.isArray(parsed.completed)) {
              showToast("صيغة ملف الاستيراد غير صالحة");
              return;
            }
            var sanitized = { version: 1, completed: {}, lastUpdated: new Date().toISOString() };
            var keys = Object.keys(parsed.completed);
            var importedCount = 0;
            for (var i = 0; i < keys.length; i += 1) {
              var k = keys[i];
              if (!Object.keys(validSet).length || validSet[k]) {
                sanitized.completed[k] = sanitizeDate(parsed.completed[k]);
                importedCount += 1;
              }
            }
            saveState(sanitized);
            paintTracker();
            hydrateSidebar(sanitized);
            showToast("تم استيراد التقدّم بنجاح (" + importedCount + " وحدة)");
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
        var empty = { version: 1, completed: {}, lastUpdated: new Date().toISOString() };
        saveState(empty);
        paintTracker();
        hydrateSidebar(empty);
        showToast("تم تصفير سجل التقدّم");
      });
    }

    paintTracker();
  }

  /* 4. Sidebar Completion Indicator */
  function hydrateSidebar(state) {
    var completed = state && state.completed ? state.completed : {};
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
    hydrateUnitBar(state);
    hydrateLanding(state);
    hydrateTracker(state);
    hydrateSidebar(state);
  }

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
