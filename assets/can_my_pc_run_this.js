/* Embeddable "Can My PC Run This?" widget for neural.download.
 * Zero external dependencies, zero CDN URLs, zero unsafe HTML/DOM sinks.
 * Matches site.css custom properties automatically across light and dark mode.
 *
 * Usage:
 *   <div data-arcane-fit-widget data-base-path=""></div>
 *   (Use data-base-path="../" on models/ and learn/*.html pages.)
 */
(function (root) {
  "use strict";

  var REDUCED_MOTION = false;
  try {
    if (root && typeof root.matchMedia === "function") {
      REDUCED_MOTION = Boolean(
        root.matchMedia("(prefers-reduced-motion: reduce)").matches
      );
    }
  } catch (_err) {
    REDUCED_MOTION = false;
  }

  var GITHUB_RESULTS = "https://github.com/steveseguin/b70-optimization-lab/blob/main/results/";
  var UNTESTED_SPEED_TEXT = "Speed check in progress (N/A)";
  var HUMAN_READ_WPS = 4;
  var METER_MAX_WPS = 365;

  function speedToMeterPct(wps) {
    if (typeof wps !== "number" || wps <= HUMAN_READ_WPS) {
      return 6;
    }
    var ratio = Math.log(wps / HUMAN_READ_WPS) / Math.log(METER_MAX_WPS / HUMAN_READ_WPS);
    return Math.round(Math.max(6, Math.min(100, ratio * 100)));
  }

  function pluralFrame(n) {
    return n + (n === 1 ? " frame" : " frames");
  }

  var SAMPLE_TEXT =
    "Local AI runs right on your own computer so your chats stay private and work even offline. You can ask questions, summarize notes, check photos, or write code without waiting on a busy cloud server or paying a monthly bill. On a fast graphics card, the whole reply pops in faster than your eyes can scan the first sentence.";
  var SAMPLE_WORDS = SAMPLE_TEXT.split(" ");

  var GPU_GROUPS = [
    {
      label: "Intel Arc Pro B70 (32 GB each — lab-tested)",
      items: [
        { id: "b70-1", name: "Intel Arc Pro B70 (1× · 32 GB)", shortName: "1× Arc Pro B70", tier: "b70", count: 1, vram: 32 },
        { id: "b70-2", name: "Intel Arc Pro B70 (2× · 64 GB total)", shortName: "2× Arc Pro B70", tier: "b70", count: 2, vram: 64 },
        { id: "b70-4", name: "Intel Arc Pro B70 (4× · 128 GB total)", shortName: "4× Arc Pro B70", tier: "b70", count: 4, vram: 128 },
        { id: "b70-6", name: "Intel Arc Pro B70 (6× · 192 GB total)", shortName: "6× Arc Pro B70", tier: "b70", count: 6, vram: 192 }
      ]
    },
    {
      label: "Other newer Intel Arc cards (speed check in progress)",
      items: [
        { id: "b65", name: "Intel Arc Pro B65 / B65 Super (32 GB)", shortName: "Arc Pro B65", tier: "untested", count: 1, vram: 32 },
        { id: "b60", name: "Intel Arc Pro B60 (24 GB)", shortName: "Arc Pro B60", tier: "untested", count: 1, vram: 24 },
        { id: "b50", name: "Intel Arc Pro B50 (16 GB)", shortName: "Arc Pro B50", tier: "untested", count: 1, vram: 16 },
        { id: "b580", name: "Intel Arc B580 (12 GB)", shortName: "Arc B580", tier: "untested", count: 1, vram: 12 },
        { id: "b570", name: "Intel Arc B570 (10 GB)", shortName: "Arc B570", tier: "untested", count: 1, vram: 10 }
      ]
    },
    {
      label: "Other computers",
      items: [
        { id: "intel-igpu", name: "Regular Intel laptop (built-in graphics)", shortName: "Intel laptop graphics", tier: "unsupported", count: 0, vram: 0 },
        { id: "mac", name: "Mac (Apple Silicon or Intel)", shortName: "Mac", tier: "unsupported", count: 0, vram: 0 },
        { id: "nvidia", name: "NVIDIA graphics card", shortName: "NVIDIA GPU", tier: "unsupported", count: 0, vram: 0 },
        { id: "amd", name: "AMD graphics card", shortName: "AMD GPU", tier: "unsupported", count: 0, vram: 0 },
        { id: "unknown", name: "Not sure yet", shortName: "Not checked yet", tier: "unknown", count: 0, vram: 0 }
      ]
    }
  ];

  var GPU_MAP = {};
  GPU_GROUPS.forEach(function (group) {
    group.items.forEach(function (item) {
      GPU_MAP[item.id] = item;
    });
  });

  var RAM_OPTIONS = [
    { value: 8, label: "8 GB" },
    { value: 16, label: "16 GB" },
    { value: 32, label: "32 GB" },
    { value: 64, label: "64 GB+" }
  ];
  var RAM_SET = { 8: true, 16: true, 32: true, 64: true };

  var GOALS = [
    { id: "ajax-9b", title: "Easy everyday chat", sub: "Ajax-9B · friendly + reads screenshots" },
    { id: "venus-agnes", title: "Fast big chat", sub: "Venus 35B / Agnes 3.1" },
    { id: "coding", title: "Best coding helper", sub: "Qwen 3.8 / Qwen4 / Devstral 24B (Linux)" },
    { id: "minicpm-o", title: "Live video + voice", sub: "MiniCPM-o 5.5" },
    { id: "deepseek-v41", title: "Giant AI", sub: "DeepSeek V4.1" }
  ];
  var GOAL_MAP = {};
  GOALS.forEach(function (g) {
    GOAL_MAP[g.id] = g;
  });

  var instanceCounter = 0;

  function sanitizeBasePath(raw) {
    if (typeof raw !== "string") {
      return "";
    }
    var trimmed = raw.trim();
    if (trimmed === "" || trimmed === "./") {
      return trimmed;
    }
    if (/^(?:\.\.\/)+$/.test(trimmed)) {
      return trimmed;
    }
    if (root && root.console && typeof root.console.warn === "function") {
      root.console.warn("cmpcrt: ignored unsupported data-base-path value");
    }
    return "";
  }

  function safeHref(basePath, target) {
    if (typeof target !== "string") {
      return "#";
    }
    if (target.indexOf("https://") === 0) {
      if (
        (target.indexOf("https://github.com/steveseguin/b70-optimization-lab/") === 0 ||
          target.indexOf("https://neural.download/") === 0 ||
          target.indexOf("https://huggingface.co/") === 0) &&
        target.indexOf("..") === -1
      ) {
        return target;
      }
      return "#";
    }
    if (/^[a-zA-Z0-9._\-\/#?=&%]+$/.test(target) && target.indexOf("//") !== 0) {
      return sanitizeBasePath(basePath) + target;
    }
    return "#";
  }

  function parseHash(hashStr) {
    var out = {};
    if (typeof hashStr !== "string" || hashStr.length < 2) {
      return out;
    }
    var cleaned = hashStr.charAt(0) === "#" ? hashStr.slice(1) : hashStr;
    var parts = cleaned.split("&");
    for (var i = 0; i < parts.length; i += 1) {
      var eq = parts[i].indexOf("=");
      if (eq <= 0) {
        continue;
      }
      var k = parts[i].slice(0, eq);
      var v = "";
      try {
        v = decodeURIComponent(parts[i].slice(eq + 1));
      } catch (_err) {
        continue;
      }
      if (k === "gpu" && Object.prototype.hasOwnProperty.call(GPU_MAP, v)) {
        out.gpu = v;
      } else if (k === "ram") {
        var n = parseInt(v, 10);
        if (String(n) === v && Object.prototype.hasOwnProperty.call(RAM_SET, n)) {
          out.ram = n;
        }
      } else if (k === "goal" && Object.prototype.hasOwnProperty.call(GOAL_MAP, v)) {
        out.goal = v;
      }
    }
    return out;
  }

  function buildHash(state) {
    var gpu = Object.prototype.hasOwnProperty.call(GPU_MAP, state.gpu) ? state.gpu : "b70-1";
    var ram = Object.prototype.hasOwnProperty.call(RAM_SET, state.ram) ? state.ram : 16;
    var goal = Object.prototype.hasOwnProperty.call(GOAL_MAP, state.goal) ? state.goal : "ajax-9b";
    return "#gpu=" + encodeURIComponent(gpu) + "&ram=" + encodeURIComponent(String(ram)) + "&goal=" + encodeURIComponent(goal);
  }

  function ramNote(ramGb, idealGb) {
    if (ramGb < idealGb) {
      return "Your " + ramGb + " GB system RAM is below the comfortable " + idealGb + " GB+ mark. Close heavy apps while loading.";
    }
    return "";
  }

  function makeAjaxSteps() {
    return {
      appSteps: [
        "Download the Arcane Desktop app for Windows 11 (no coding tools needed).",
        "Pick Ajax-9B in Arcane Desktop — auto-bundle builds from main (b38c7a37c8+, shipping in v2.12; not in public v2.11) fetch companion files automatically.",
        "Click Start and say hi — you can type or drop in a screenshot."
      ],
      cliSteps: [
        "Install the Windows 11 portable ZIP (or Linux CLI) from the Downloads page.",
        "Run the two commands below using a build from main (b38c7a37c8+, shipping in v2.12; public v2.11 does not include LoRA or auto-fetch yet).",
        "Start chatting right away in your browser or connected app."
      ],
      command: "b70 pull ajax-9b && b70 run ajax-9b"
    };
  }

  function makeBuilderSteps(modelLabel, builderHref, extraCliNote, linuxOnlySpeed) {
    var winNote = linuxOnlySpeed
      ? " (Windows 11 speed is not tested yet; steps work on Linux today.)"
      : "";
    return {
      appSteps: [
        linuxOnlySpeed
          ? "Download Arcane from the Downloads page — Linux is tested today for this speed."
          : "Download Arcane Desktop (or the Windows 11 portable ZIP) from the Downloads page.",
        "Choose " + modelLabel + " inside the app or copy the matched setup from the Command Builder." + winNote,
        "Click Start to chat privately on your own computer."
      ],
      cliSteps: [
        linuxOnlySpeed
          ? "Install the Linux CLI (or the Windows 11 portable ZIP — Windows speed sweep pending)."
          : "Unzip the Windows 11 portable bundle (or install the Linux CLI) — no Python needed.",
        "Open the Command Builder to copy the exact launch line for " + modelLabel + ".",
        extraCliNote || "Run that line and open the status page to confirm everything loaded cleanly."
      ],
      command: "",
      builderHref: builderHref
    };
  }

  function evaluateFit(gpuId, ramGb, goalId) {
    var gpu = Object.prototype.hasOwnProperty.call(GPU_MAP, gpuId) ? GPU_MAP[gpuId] : GPU_MAP["b70-1"];
    var ram = Object.prototype.hasOwnProperty.call(RAM_SET, ramGb) ? ramGb : 16;
    var goal = Object.prototype.hasOwnProperty.call(GOAL_MAP, goalId) ? GOAL_MAP[goalId] : GOAL_MAP["ajax-9b"];

    var res = {
      gpu: gpu,
      ram: ram,
      goal: goal,
      badgeTone: "blue",
      badgeText: "",
      verdict: "",
      summary: "",
      speedLabel: "Estimated real-world speed",
      speedValue: "",
      speedNote: "",
      speedModes: null,
      meterPct: 0,
      meterTone: "green",
      viz: null,
      stepsMode: "dual",
      appSteps: [],
      cliSteps: [],
      command: "",
      primaryLink: { label: "Go to Downloads", href: "downloads.html" },
      secondaryLink: null,
      altGoal: null,
      detailsParagraphs: [],
      detailsBullets: [],
      detailsLinks: []
    };

    /* ---- 1. Not sure yet ---- */
    if (gpu.tier === "unknown") {
      res.badgeTone = "blue";
      res.badgeText = "Check your card first";
      res.verdict = "Take 10 seconds to find your graphics card name.";
      res.summary = "Once you pick your card in step 1, we will tell you honestly if it fits and how fast it feels.";
      res.speedValue = "Depends on your card";
      res.speedNote = "Intel Arc Pro B70 is lab-tested today. Other newer Intel Arc cards show N/A while real-world checks finish.";
      res.stepsMode = "single";
      res.appSteps = [
        "On Windows, press Ctrl + Shift + Esc to open Task Manager.",
        "Click the Performance tab, then click GPU at the bottom of the left list.",
        "Read the card name and Dedicated GPU memory, then pick it in step 1."
      ];
      res.primaryLink = { label: "Windows 11 quick start", href: "learn/windows-quickstart-ui.html" };
      res.secondaryLink = { label: "All guides", href: "learn.html" };
      res.detailsParagraphs = [
        "On Mac, click the Apple menu → About This Mac → Chip or Graphics. On Linux, run lspci | grep -iE 'vga|display|3d'.",
        "If you have two graphics cards (for example a laptop built-in chip plus an Intel Arc card), pick the bigger Intel Arc card."
      ];
      return res;
    }

    /* ---- 2. Unsupported platforms on Windows bundle ---- */
    if (gpu.tier === "unsupported") {
      res.badgeTone = "gray";
      res.badgeText = "Not supported on Windows bundle yet";
      res.speedValue = "Not supported on Windows bundle yet";
      res.stepsMode = "single";

      if (gpu.id === "intel-igpu") {
        res.verdict = "Built-in laptop graphics aren't supported on this bundle yet.";
        res.summary = "Regular Intel laptop graphics share your regular memory and need different tuning than desktop Arc cards.";
        res.speedNote = "We do not want you to waste time on a huge download that won't run well here.";
        res.appSteps = [
          "Skip the Windows 11 Intel Arc download for now.",
          "Double-check Task Manager → Performance → GPU in case you also have a second card (GPU 1).",
          "Check back on the hardware testing guide if you want to help test future laptop support."
        ];
        res.primaryLink = { label: "Hardware testing guide", href: "learn/intel-b580-b50-b60-testing.html" };
        res.detailsBullets = [
          "Regular integrated Intel chips share system RAM instead of using fast dedicated card memory.",
          "Community read-only diagnostic reports from newer Intel Core Ultra laptops are welcome under docs/contribution-verification.md."
        ];
      } else if (gpu.id === "mac") {
        res.verdict = "Mac isn't supported on the Windows bundle yet.";
        res.summary = "Our Windows 11 bundle is built specifically for Intel Arc graphics cards.";
        res.speedNote = "No fake speed shown — you'll get a much better experience with native Mac tools for now.";
        res.appSteps = [
          "Skip the Windows 11 Intel Arc download.",
          "For local AI on a Mac, look for native Apple Silicon builds of llama.cpp or MLX tools.",
          "Bookmark neural.download if you ever add a Windows or Linux Intel Arc machine."
        ];
        res.primaryLink = { label: "Browse open models", href: "models/" };
        res.detailsBullets = [
          "Arcane's Windows 11 portable ZIP targets Intel Arc discrete GPUs via Level Zero / SYCL.",
          "Models listed here (like Ajax-9B, Qwen4, and MiniCPM-o 5.5) are open-weight GGUF releases you can learn about on the Models page."
        ];
      } else if (gpu.id === "nvidia") {
        res.verdict = "Standalone NVIDIA cards aren't supported on the Windows bundle yet.";
        res.summary = "Our Windows 11 bundle is tuned specifically for Intel Arc graphics cards.";
        res.speedNote = "Skip this bundle if you only have an NVIDIA card — no unverified speed estimates shown.";
        res.appSteps = [
          "Skip the Intel Arc Windows 11 bundle for now.",
          "If you only have an NVIDIA card, use a standard CUDA build of llama.cpp instead.",
          "Follow the multi-card guide if you ever pair an NVIDIA card with an Intel Arc Pro B70 later."
        ];
        res.primaryLink = { label: "Multi-GPU & P2P guide", href: "learn/hybrid-multi-gpu-p2p.html" };
        res.detailsBullets = [
          "Arcane's main Windows 11 portable ZIP bundles Intel Arc AOT kernels only.",
          "Multi-vendor hybrid experiments pair an Intel Arc Pro B70 with a second card and are tracked separately from the standard Windows bundle."
        ];
      } else {
        /* amd */
        res.verdict = "Standalone AMD cards aren't supported on the Windows bundle yet.";
        res.summary = "Our standard Windows 11 bundle targets Intel Arc cards — though an experimental hybrid runner exists for PCs with both a B70 and an AMD RX 9060 XT.";
        res.speedNote = "No standalone AMD speed estimate is shown here so we never mislead you.";
        res.appSteps = [
          "Skip the standard Intel Arc Windows 11 bundle if you only have an AMD card.",
          "If you also have an Intel Arc Pro B70 in the same PC, check the hybrid guide below.",
          "Otherwise check standard ROCm / Vulkan builds for standalone AMD cards."
        ];
        res.primaryLink = { label: "Hybrid B70 + AMD guide", href: "learn/hybrid-multi-gpu-p2p.html" };
        res.detailsParagraphs = [
          "The separate experimental arcane_hybrid_run tool (not arcane-serve.cmd or universal_server.py) has receipt-backed Windows 11 runs combining 1× Intel Arc Pro B70 + AMD RX 9060 XT (48 GiB pool): 38.95 tok/s on Qwen3-8B Q4_K_M (1.08× vs solo B70 36.14 tok/s) and 26.35 tok/s on Qwen3-30B-A3B Q4_K_M (1.020× vs 25.84 tok/s), both 24/24 exact vs solo B70."
        ];
        res.detailsLinks = [
          { label: "Hybrid Qwen3-8B receipt", href: GITHUB_RESULTS + "hybrid-win11-qwen3-8b-q4km-b70-rx9060xt.md" },
          { label: "Hybrid 30B-A3B receipt", href: GITHUB_RESULTS + "hybrid-win11-qwen3-30b-a3b-q4km-b70-rx9060xt.md" }
        ];
      }
      return res;
    }

    /* ---- 3. Untested newer Intel Arc cards (STRICTLY N/A!) ---- */
    if (gpu.tier === "untested") {
      res.speedValue = UNTESTED_SPEED_TEXT;
      res.speedLabel = "Speed on " + gpu.shortName;
      res.viz = { kind: "na", label: "Speed animation unlocks after a real " + gpu.shortName + " test result is submitted." };
      res.detailsBullets = [
        "We never fill " + gpu.shortName + " speeds from capped Arc Pro B70 runs or other apps' benchmarks."
      ];
      if (gpu.id === "b580" || gpu.id === "b50" || gpu.id === "b60") {
        res.detailsBullets.push("Kernel packs for bmg_g21 (B580 / Pro B50 / Pro B60) are cross-compiled and parity-checked (76 AOT images, 6,590 kernels, zero diffs vs bmg_g31), awaiting native silicon speed receipts.");
      }
      res.detailsLinks = [
        { label: "AOT parity receipt", href: GITHUB_RESULTS + "bmg-g21-linux-aot-readiness-steve-b70s.md" },
        { label: "Contribute a real test", href: "learn/intel-b580-b50-b60-testing.html" }
      ];
      if (gpu.id === "b65") {
        res.detailsBullets.push("Note: Arc Pro B65 vs B65 Super hardware identification checks xe_core_count == 20 and clock/power signals, not PCI ID alone.");
      }

      if (goal.id === "ajax-9b") {
        var ajax = makeAjaxSteps();
        var cozy = gpu.vram <= 10;
        res.badgeTone = "blue";
        res.badgeText = ram < 16 ? "Fits on paper · 16 GB+ RAM best" : "Fits on paper · check in progress";
        res.verdict = "Should fit on your " + gpu.shortName + " — real speed check in progress.";
        res.summary = (cozy
          ? "Ajax-9B's files are ~7 GB (plus extra room for chat memory and Windows), so 10 GB is cozy — close games or heavy tabs first."
          : "Ajax-9B's files are ~7 GB (plus room for chat memory), so it fits comfortably on " + gpu.vram + " GB.") +
          (ram < 16 ? " " + ramNote(ram, 16) : "");
        res.speedNote = "We have not published a verified real-card speed for " + gpu.shortName + " yet — no guesses here.";
        res.appSteps = ajax.appSteps;
        res.cliSteps = ajax.cliSteps;
        res.command = ajax.command;
        res.primaryLink = { label: "Ajax-9B beginner guide", href: "learn/windows-ajax-9b-odysseus.html" };
        res.secondaryLink = { label: "Help test " + gpu.shortName, href: "learn/intel-b580-b50-b60-testing.html" };
        res.detailsBullets.push("Ajax-9B total footprint: ~7.05 GB (ajax-base-Q4_K_M.gguf 5.78 GB + required ajax-adapter-f32.gguf 346 MB LoRA + mmproj-ajax-f16.gguf 918 MB).");
        res.detailsBullets.push("Older CLI builds before auto-LoRA need --lora ajax-adapter-f32.gguf --vision mmproj-ajax-f16.gguf explicitly.");
      } else if (goal.id === "venus-agnes") {
        if (gpu.vram >= 24) {
          var va = makeBuilderSteps("Venus 35B or Agnes 3.1", "downloads.html?model=venus&cards=1#configurator");
          res.badgeTone = "blue";
          res.badgeText = gpu.vram === 24 ? "Tight fit · check in progress" : "Fits on paper · check in progress";
          res.verdict = (gpu.vram === 24
            ? "Compact version fits your 24 GB card — speed check in progress."
            : "Should fit on your " + gpu.shortName + " — real speed check in progress.");
          res.summary = (gpu.vram === 24
            ? "Full-size Venus 35B / Agnes 3.1 fills nearly all 24 GB, so pick a compact version for comfortable room."
            : "32 GB of graphics memory holds Venus 35B or Agnes 3.1 comfortably.") +
            (ram < 16 ? " " + ramNote(ram, 16) : "");
          res.speedNote = "No verified native " + gpu.shortName + " speed receipt is posted yet.";
          res.appSteps = va.appSteps;
          res.cliSteps = va.cliSteps;
          res.primaryLink = { label: "Open Command Builder", href: va.builderHref };
          res.secondaryLink = { label: "Help test " + gpu.shortName, href: "learn/intel-b580-b50-b60-testing.html" };
        } else if (gpu.vram >= 16) {
          var va16 = makeBuilderSteps("compact Agnes 3.1 / Venus 35B", "downloads.html?model=venus&cards=1#configurator");
          res.badgeTone = "blue";
          res.badgeText = "Compact version fits · check in progress";
          res.verdict = "A smaller compact download can fit your 16 GB card.";
          res.summary = "Full-size versions need more than 16 GB, so use a compact version (like IQ2_M / IQ2_XS)." +
            (ram < 16 ? " " + ramNote(ram, 16) : "");
          res.speedNote = "Native " + gpu.shortName + " speed is still unmeasured (N/A).";
          res.appSteps = va16.appSteps;
          res.cliSteps = va16.cliSteps;
          res.primaryLink = { label: "Help test " + gpu.shortName, href: "learn/intel-b580-b50-b60-testing.html" };
          res.altGoal = { id: "ajax-9b", label: "Try Easy everyday chat (Ajax-9B)" };
        } else {
          res.badgeTone = "gray";
          res.badgeText = "Too big for " + gpu.vram + " GB card";
          res.verdict = "Venus 35B / Agnes 3.1 is too big for " + gpu.vram + " GB of graphics memory.";
          res.summary = "Pick Easy everyday chat (Ajax-9B) instead — it fits comfortably in ~7 GB and still reads screenshots.";
          res.speedNote = "Native " + gpu.shortName + " speed is unmeasured (N/A) and this model won't fit comfortably without spilling to slower memory.";
          res.stepsMode = "single";
          res.appSteps = [
            "Click the button above to switch to Ajax-9B (~7 GB files).",
            "Download Arcane Desktop (or use the CLI steps after switching).",
            "Optional: run the quick no-upload check to help add real " + gpu.shortName + " speeds."
          ];
          res.primaryLink = { label: "Ajax-9B beginner guide", href: "learn/windows-ajax-9b-odysseus.html" };
          res.secondaryLink = { label: "Help test " + gpu.shortName, href: "learn/intel-b580-b50-b60-testing.html" };
          res.altGoal = { id: "ajax-9b", label: "Switch to Ajax-9B" };
        }
      } else if (goal.id === "coding") {
        if (gpu.vram >= 24) {
          var q = makeBuilderSteps("Qwen4 35B-A3B or Qwen3.8 27B", "downloads.html?model=qwen4&cards=1#configurator");
          res.badgeTone = "blue";
          res.badgeText = "Fits on paper · check in progress";
          res.verdict = "Both coding helpers fit your " + gpu.shortName + " — speed check in progress.";
          res.summary = (gpu.vram === 24
            ? "24 GB holds Qwen4 35B-A3B or Qwen3.8 27B (4-bit). Keep extra apps closed for longer code files."
            : "32 GB gives generous room for Qwen4 35B-A3B or Qwen3.8 27B on long coding sessions.") +
            (ram < 16 ? " " + ramNote(ram, 16) : "");
          res.speedNote = "We keep " + gpu.shortName + " strictly at N/A until a native receipt lands.";
          res.appSteps = q.appSteps;
          res.cliSteps = q.cliSteps;
          res.primaryLink = { label: "Connect coding apps guide", href: "learn/connect-agents-and-ssn.html" };
          res.secondaryLink = { label: "Help test " + gpu.shortName, href: "learn/intel-b580-b50-b60-testing.html" };
        } else if (gpu.vram >= 16) {
          var q16 = makeBuilderSteps("compact Qwen4 35B-A3B", "downloads.html?model=qwen4&cards=1#configurator");
          res.badgeTone = "blue";
          res.badgeText = "Compact Qwen4 fits · check in progress";
          res.verdict = "A compact version of Qwen4 35B-A3B fits your 16 GB card.";
          res.summary = "Use the smaller UD-IQ4_XS option for Qwen4 35B-A3B (full Qwen3.8 27B needs more memory)." +
            (ram < 16 ? " " + ramNote(ram, 16) : "");
          res.speedNote = "Native " + gpu.shortName + " speed is still unmeasured (N/A).";
          res.appSteps = q16.appSteps;
          res.cliSteps = q16.cliSteps;
          res.primaryLink = { label: "Connect coding apps guide", href: "learn/connect-agents-and-ssn.html" };
          res.altGoal = { id: "ajax-9b", label: "Try Easy everyday chat (Ajax-9B)" };
        } else {
          res.badgeTone = "gray";
          res.badgeText = "Needs more memory (" + gpu.vram + " GB)";
          res.verdict = "Qwen 3.8 / Qwen4 coding helpers need more than " + gpu.vram + " GB of graphics memory.";
          res.summary = "For a smooth experience on " + gpu.shortName + ", start with Ajax-9B (~7 GB files) first.";
          res.speedNote = "Native " + gpu.shortName + " speed is unmeasured (N/A) — we don't post guessed speeds.";
          res.stepsMode = "single";
          res.appSteps = [
            "Switch to Ajax-9B using the button above to get started fast.",
            "Install Arcane Desktop (or switch to Ajax-9B for the CLI commands).",
            "Note: for strict coding agents later, a 16 GB+ or 32 GB card gives much more room."
          ];
          res.primaryLink = { label: "Ajax-9B beginner guide", href: "learn/windows-ajax-9b-odysseus.html" };
          res.altGoal = { id: "ajax-9b", label: "Switch to Ajax-9B" };
        }
      } else if (goal.id === "minicpm-o") {
        if (gpu.vram >= 32) {
          res.badgeTone = "blue";
          res.badgeText = "Fits on paper · check in progress";
          res.verdict = "32 GB fits all four video and voice parts — speed check in progress.";
          res.summary = "MiniCPM-o 5.5 needs about 24.2 GB of graphics memory for live video, hearing, and speaking together." +
            (ram < 16 ? " " + ramNote(ram, 16) : "");
          res.speedNote = "Native " + gpu.shortName + " video frame rate is still N/A until a real card receipt lands.";
          res.appSteps = [
            "Open the Downloads page and grab the single portable bundle (or Arcane Desktop).",
            "Follow the MiniCPM-o 5.5 guide to fetch the verified 10-file voice & vision pack.",
            "Run the read-only check first, then open the live omni test page."
          ];
          res.cliSteps = [
            "Install the portable bundle / CLI from the Downloads page.",
            "Download the verified 10-file omni pack with the command below.",
            "Launch with the server guide (voice & speech use bin/arcane, not plain b70)."
          ];
          res.command = "b70 pull minicpm-o-5.5 --omni";
          res.primaryLink = { label: "MiniCPM-o 5.5 guide", href: "learn/minicpm-o-55-omni.html" };
          res.secondaryLink = { label: "Help test " + gpu.shortName, href: "learn/intel-b580-b50-b60-testing.html" };
          res.detailsBullets.push("MiniCPM-o 5.5 ready VRAM: 24.156 GiB across thinker (19.71 GiB) + vision (1,288 MiB) + audio (687 MiB) + TTS (1,000 MiB) + token2wav (1,060 MiB) + 128 MiB picture slab.");
        } else if (gpu.vram === 24) {
          res.badgeTone = "blue";
          res.badgeText = "Doesn't fully fit in 24 GB · N/A";
          res.verdict = "MiniCPM-o 5.5 needs ~24.2 GB — slightly over a 24 GB card.";
          res.summary = "All four parts together measured 24.156 GiB at launch on B70, which is slightly above a 24 GB card once Windows desktop memory is included.";
          res.speedNote = "Native " + gpu.shortName + " speed is N/A — use a 32 GB card for all four live voice & video parts.";
          res.stepsMode = "single";
          res.appSteps = [
            "Try Ajax-9B first if you mainly want fast chat + still screenshots.",
            "Read the MiniCPM-o 5.5 guide to see the exact memory breakdown across all four parts.",
            "Share a no-upload diagnostic check in the testing guide if you test on a 24 GB card."
          ];
          res.primaryLink = { label: "MiniCPM-o 5.5 guide", href: "learn/minicpm-o-55-omni.html" };
          res.altGoal = { id: "ajax-9b", label: "Try Ajax-9B (reads screenshots)" };
          res.detailsBullets.push("Ready VRAM on B70 was measured at 24.156 GiB (fdinfo) / 24.04 GiB (engine log); 19.71 GiB thinker alone plus 4 sidecars exceeds 24.0 GiB.");
        } else {
          res.badgeTone = "gray";
          res.badgeText = "Needs a 32 GB card";
          res.verdict = "MiniCPM-o 5.5 is too big for " + gpu.vram + " GB of graphics memory.";
          res.summary = "All four live video and voice parts together need ~24.2 GB (32 GB card recommended). Ajax-9B still lets you share screenshots on this card!";
          res.speedNote = "Native " + gpu.shortName + " speed is unmeasured (N/A) and this bundle will not fit.";
          res.stepsMode = "single";
          res.appSteps = [
            "Click the button above to switch to Ajax-9B (reads screenshots too).",
            "Download Arcane Desktop (or switch to Ajax-9B for CLI commands).",
            "Keep MiniCPM-o 5.5 in mind if you later upgrade to a 32 GB card."
          ];
          res.primaryLink = { label: "Ajax-9B beginner guide", href: "learn/windows-ajax-9b-odysseus.html" };
          res.altGoal = { id: "ajax-9b", label: "Switch to Ajax-9B (with screenshots)" };
        }
      } else {
        /* deepseek-v41 on untested */
        if (gpu.vram >= 24 && ram >= 64) {
          res.badgeTone = "blue";
          res.badgeText = "Needs RAM streaming · N/A";
          res.verdict = "Only possible by spilling into your 64 GB+ RAM — check in progress.";
          res.summary = "DeepSeek V4.1 is huge (748B). A single " + gpu.shortName + " must stream parts from system RAM and fast SSD storage.";
          res.speedNote = "Native " + gpu.shortName + " speed is N/A and will be much slower than a 6-card workstation.";
          res.stepsMode = "single";
          res.appSteps = [
            "For fast everyday answers, start with Venus 35B / Agnes 3.1 or Ajax-9B instead.",
            "If you want to experiment with DeepSeek V4.1 streaming, open the Downloads section below.",
            "Turn off speculative drafting (--no-drafter) while streaming experts from RAM/NVMe."
          ];
          res.primaryLink = { label: "DeepSeek setup notes", href: "downloads.html#release-v21-results" };
          res.altGoal = { id: "venus-agnes", label: "Switch to Fast big chat" };
        } else {
          res.badgeTone = "gray";
          res.badgeText = "Needs more cards or 64 GB+ RAM";
          res.verdict = "DeepSeek V4.1 is way too big for this setup.";
          res.summary = "This giant 748B model is built for multi-card workstations (or 64 GB+ system RAM with slow streaming).";
          res.speedNote = "Native " + gpu.shortName + " speed is N/A — pick a right-sized model for a much better experience.";
          res.stepsMode = "single";
          res.appSteps = [
            "Pick Ajax-9B (on 10–16 GB cards) or Venus 35B / Agnes 3.1 (on 24–32 GB cards).",
            "Download Arcane Desktop and choose that smaller, snappier model.",
            "Save DeepSeek V4.1 for when you have 64 GB+ RAM or multiple 32 GB cards."
          ];
          res.primaryLink = { label: "Browse smaller models", href: "models/" };
          res.altGoal = { id: gpu.vram >= 24 ? "venus-agnes" : "ajax-9b", label: gpu.vram >= 24 ? "Switch to Fast big chat" : "Switch to Ajax-9B" };
        }
      }
      return res;
    }

    /* ---- 4. Lab-tested Intel Arc Pro B70 (1x / 2x / 4x / 6x) ---- */
    if (goal.id === "ajax-9b") {
      var ajaxB70 = makeAjaxSteps();
      res.badgeTone = ram >= 16 ? "green" : "blue";
      res.badgeText = ram >= 16 ? "Ready to run" : "Runs · 16 GB+ RAM recommended";
      res.verdict = gpu.count === 1
        ? "Yes — Ajax-9B runs fast and smooth on your Arc Pro B70!"
        : "Yes — Ajax-9B runs effortlessly on 1 of your " + gpu.count + " B70 cards!";
      res.summary = (gpu.count > 1
        ? "Ajax-9B uses 1 card (~7 GB), leaving your other " + (gpu.count - 1) + " card(s) free for other models or chats."
        : "Uses about 7 GB of your 32 GB card — plenty of room left for long chats and screenshots.") +
        (ram < 16 ? " " + ramNote(ram, 16) : "");
      res.speedValue = "~45 words/sec";
      res.speedNote = "About a short paragraph (~45 words) every second — way faster than you can read. Speed measured on Linux & Windows 11.";
      res.meterPct = speedToMeterPct(45);
      res.meterTone = "green";
      res.viz = { kind: "words", wps: 45, shortLabel: "Ajax-9B", label: "Ajax-9B (~45 words/sec)" };
      res.appSteps = ajaxB70.appSteps;
      res.cliSteps = ajaxB70.cliSteps;
      res.command = ajaxB70.command;
      res.primaryLink = { label: "Ajax-9B beginner guide", href: "learn/windows-ajax-9b-odysseus.html" };
      res.secondaryLink = { label: "Downloads", href: "downloads.html" };
      res.detailsParagraphs = [
        "Measured on 1× Arc Pro B70 with the mandatory LoRA adapter loaded (--lora ajax-adapter-f32.gguf:1.0, 330.2 MiB VRAM): Linux 61.17 tok/s Lossless (~45 words/sec at ~1.33 tokens/word); Win11 Home (R10B–R10G Wave 5) 60.08 tok/s Lossless f16 8K (~45 words/sec) and T=0.6 sampled 59.21 LL f16 / 57.25 Bal q8_0. Base-only Q4_K_M without LoRA (plain Qwen3.5-9B) decoded at 82.92 tok/s (~60 words/sec) with 13 ms image encoding on Win11 — never mix base-only speed with real Ajax-9B speed."
      ];
      res.detailsBullets = [
        "Total weight footprint: ~7.05 GB (ajax-base-Q4_K_M.gguf 5.78 GB + ajax-adapter-f32.gguf 346 MB + mmproj-ajax-f16.gguf 918 MB).",
        "Automatic add-on setup (role=\"lora\" + optional vision) works in builds made from current main (b38c7a37c8 or newer) and ships in v2.12. The public v2.11 download does not include LoRA or auto-fetch yet; manual launches on older LoRA-capable builds need --lora and --vision.",
        "Studio mode and TP>1 reject --lora, so on multi-card rigs Ajax-9B runs on a single B70."
      ];
      res.detailsLinks = [
        { label: "Linux Ajax-9B LoRA receipt", href: GITHUB_RESULTS + "ajax9b-gguf-lora-steve-b70s.md" },
        { label: "Win11 + Odysseus guide", href: "learn/windows-ajax-9b-odysseus.html" }
      ];
      return res;
    }

    if (goal.id === "venus-agnes") {
      var vaB70 = makeBuilderSteps("Venus 35B or Agnes 3.1", "downloads.html?model=venus&cards=1#configurator");
      res.badgeTone = ram >= 16 ? "green" : "blue";
      res.badgeText = ram >= 16 ? "Ready to run" : "Runs tight on 8 GB RAM";
      res.verdict = gpu.count === 1
        ? "Yes — Venus 35B and Agnes 3.1 fly on your Arc Pro B70!"
        : "Yes — each chat flies on 1 card, and your extra cards handle more chats at once!";
      res.summary = "Fast, smart everyday assistants with crisp screenshot understanding — tested live on Windows 11." +
        (ram < 16 ? " " + ramNote(ram, 16) : "");
      res.speedValue = "~96–98 words/sec";
      res.speedNote = "Typical creative chat (Lossless, T=0.6) on Windows 11 1× B70 — up to ~115–148 words/sec in repeated-text (T=0) lab tests.";
      res.meterPct = speedToMeterPct(97);
      res.meterTone = "green";
      res.viz = { kind: "words", wps: 97, displayWps: "~96–98", shortLabel: "Venus / Agnes", label: "Venus / Agnes typical chat (~96–98 words/sec)" };
      res.appSteps = vaB70.appSteps;
      res.cliSteps = vaB70.cliSteps;
      res.primaryLink = { label: "Build launch command", href: vaB70.builderHref };
      res.secondaryLink = { label: "Browse models", href: "models/" };
      res.detailsBullets = [
        "Agent-Venus-35BA3B Q4_K_M (netprojects/Agent-Venus-35BA3B-GGUF), Win11 Home 1× B70 (R10B–R10G Wave 5): typical T=0.6 sampled chat 128.09 tok/s (~96 words/sec) Lossless f16 / 143.84 Balanced q8_0; --chat T=0 131.13 (~98 words/sec); repeated-ID T=0 lab test 152.92 tok/s (~115 words/sec) Lossless f16 8K · 154.92 Lossless 32K · 2,851.5 PF Balanced q8 · 261.82 wide4 exact · 19 ms BF16 image encoding (224×224). Linux Wave 6B IQ2_S: 118.05 tok/s Lossless (128-tok, 13.54 GiB, mtp=2); IQ2_XS: 110.64 tok/s (9-tok smoke; Win11 IQ2_S: N/A).",
        "Agnes-3.1-Flash Q4_K_M (Preyazz/Agnes-3.1-Flash-GGUF), Win11 Home 1× B70 (R10B–R10G Wave 5): typical T=0.6 sampled chat 130.70 tok/s (~98 words/sec) Lossless f16 / 144.38 Balanced q8_0; --chat T=0 137.12 (~103 words/sec); repeated-ID T=0 lab test 196.69–198.41 tok/s (~148 words/sec) Lossless f16 8K/32K · 197.02 Balanced f16 / 196.48 Balanced q8 8K (5,672.2 PF) · 260.95 wide4 exact · 20 ms image encoding (224×224). Linux IQ2_S: 150.97 tok/s (32-tok smoke, 79.2% MTP accept, lossless mtp=2).",
        "Lossless vs Balanced, creative chat (T=0.6) vs repeated-text lab tests (T=0), and single-stream vs wide4 aggregate figures are kept strictly separate above — never mixed."
      ];
      return res;
    }

    if (goal.id === "coding") {
      var qB70 = makeBuilderSteps(
        gpu.count === 2 ? "Qwen3.8 27B (2 cards) or Qwen4 35B-A3B (1 card)" : "Qwen4 35B-A3B",
        "downloads.html?model=qwen4&cards=" + (gpu.count >= 6 ? "6" : (gpu.count >= 4 ? "4" : (gpu.count === 2 ? "2" : "1"))) + "#configurator",
        "",
        true
      );
      res.badgeTone = ram >= 16 ? "green" : "blue";
      res.badgeText = ram >= 16 ? "Ready to run" : "Runs tight on 8 GB RAM";
      res.appSteps = qB70.appSteps;
      res.cliSteps = qB70.cliSteps;
      res.primaryLink = { label: "Connect coding apps guide", href: "learn/connect-agents-and-ssn.html" };
      res.secondaryLink = { label: "Open Command Builder", href: qB70.builderHref };

      if (gpu.count === 1) {
        res.verdict = "Yes — Qwen4 35B-A3B is our top 1-card coding helper!";
        res.summary = "Built for tools like Claude Code, Codex CLI, OpenCode, and Cline. (Windows 11 speed sweep is still pending; speed below is measured on Linux.)" +
          (ram < 16 ? " " + ramNote(ram, 16) : "");
        res.speedValue = "~190–240 words/sec";
        res.speedNote = "Exact (full-precision) mode on Linux 1× B70 — writes full code functions almost instantly.";
        res.meterPct = speedToMeterPct(215);
        res.meterTone = "green";
        res.viz = { kind: "words", wps: 215, displayWps: "~190–240", shortLabel: "Qwen4 (Linux)", label: "Qwen4 Exact, Linux (~190–240 words/sec)" };
      } else if (gpu.count === 2) {
        res.verdict = "Yes — 2× B70 unlocks full Qwen3.8 27B coding (plus Qwen4)!";
        res.summary = "You can run full Qwen3.8 27B across both cards, OR run Qwen4 35B-A3B on 1 card for faster single-chat typing. (Speeds measured on Linux.)" +
          (ram < 16 ? " " + ramNote(ram, 16) : "");
        res.speedValue = "~50 words/sec (Qwen3.8) · ~190–240 (Qwen4)";
        res.speedNote = "Exact (full-precision) Linux tests. Qwen3.8 27B uses both cards together; Qwen4 runs super fast on 1 card.";
        res.meterPct = speedToMeterPct(50);
        res.meterTone = "green";
        res.viz = { kind: "words", wps: 50, displayWps: "~50", shortLabel: "Qwen3.8 (2×)", label: "Qwen3.8 27B 2-card (~50 words/sec)" };
      } else if (gpu.count === 4) {
        res.verdict = "Yes — 4× B70 runs Qwen4 at blazing workstation speed!";
        res.summary = "Runs Qwen4 35B-A3B (including full uncompressed weights) with massive headroom for long codebases. (Speed measured on Linux.)" +
          (ram < 16 ? " " + ramNote(ram, 16) : "");
        res.speedValue = "~365 words/sec";
        res.speedNote = "Exact (full-precision) mode on Linux 4× B70 (short-prompt test) — faster than a blink per line of code.";
        res.meterPct = speedToMeterPct(365);
        res.meterTone = "green";
        res.viz = { kind: "words", wps: 365, displayWps: "~365", shortLabel: "Qwen4 (4×)", label: "Qwen4 4× B70 Exact (~365 words/sec)" };
      } else {
        /* 6x B70 */
        res.verdict = "Yes — 6× B70 powers an entire team coding swarm!";
        res.summary = "Runs six parallel Qwen4 copies across your cards for many coding sessions at the same time. (Speed measured on Linux.)" +
          (ram < 16 ? " " + ramNote(ram, 16) : "");
        res.speedValue = "~895 words/sec (team total)";
        res.speedNote = "Combined Exact (full-precision) speed across many simultaneous chats on Linux 6× B70 — not a single chat.";
        res.meterPct = speedToMeterPct(215);
        res.meterTone = "green";
        res.viz = { kind: "words", wps: 215, displayWps: "~190–240/chat", shortLabel: "Per-chat Qwen4", label: "Per-chat ~190–240 (~895 team total)" };
      }

      res.detailsBullets = [
        "1× B70 Linux (v2.0-universal, short T=0, 3-prompt mean, DF2): Qwen4-35B-A3B UD-Q4_K_XL = 250.7 LL / 277.9 Bal / 301.7 Spd tok/s (10,045–10,861 4K PP). XeBit4 = 313.1 LL / 328.6 Bal / 367.8 Spd tok/s (12,543–13,104 4K PP). Native Win11 v2.12 Qwen4 sweep pending.",
        "1× B70 Linux alt — Devstral Small 2 24B (mistral3, Apache-2.0, unsloth UD-Q4_K_XL 13.51 GiB HF GGUF, 14.28 GiB VRAM, Wave 6B commit 54ce0c7b92): 29.69 tok/s Lossless (~22 words/sec) / 29.71 Balanced (ctx=4096, gen=64, identical tokens; 4×2,048 wide split-K 58.65 vs 46.18 agg, 1.2700× exact). Needs build newer than v2.11; Windows 11 and bmg_g21 (B580 / Pro B50 / Pro B60) remain N/A.",
        "2× B70 Linux Qwen3.8-27B (llama.cpp SYCL TP2, F16 KV): 64.237 tok/s (Q4_K_M + Q4_0 MTP2) · 49.718 tok/s target-only · 36.726 tok/s Q8_0.",
        "4× B70 Linux Qwen4 XeBit4 (v2.0 short, DF2): 473.1 LL / 533.0 Bal (T=0) / 574.0 Spd (T=0) tok/s.",
        "6× B70 Linux Qwen4 XeBit4 (W25N–W27E, 6×1, s32, C=192, 2K shared): 1,165.2 LL / 3,330.8 Bal tok/s aggregate (37,774 uncached / 119,663 shared PP). Keep preserve_thinking=True enabled for coding agents."
      ];
      res.detailsLinks = [
        { label: "Devstral Small 2 24B (Linux Wave 6B)", href: "models/devstral-small-2-24b.html" },
        { label: "Connect coding apps guide", href: "learn/connect-agents-and-ssn.html" }
      ];
      return res;
    }

    if (goal.id === "minicpm-o") {
      res.badgeTone = ram >= 16 ? "green" : "blue";
      res.badgeText = ram >= 16 ? "Ready to run" : "Runs tight on 8 GB RAM";
      res.verdict = gpu.count === 1
        ? "Yes — MiniCPM-o 5.5 sees 1080p video, hears audio, and speaks back!"
        : "Yes — MiniCPM-o 5.5 runs on 1 B70 card (leaving " + (gpu.count - 1) + " free)!";
      res.summary = "All four parts (brain, vision, ears, and natural voice) fit together in ~24.2 GB on a single 32 GB B70." +
        (ram < 16 ? " " + ramNote(ram, 16) : "");
      res.speedLabel = "Fresh full-detail 1080p video speed (1× B70)";
      res.speedValue = "~5 fresh 1080p frames/sec (Balanced)";
      res.speedNote = "Balanced mode (faster, with tiny rounding differences) handles live watching best. Exact / Lossless mode (full precision) checks ~2.7 fresh 1080p frames/sec.";
      res.speedModes = [
        { tag: "Balanced (faster)", value: "~5 FPS", sub: "5.12 FPS · 195 ms fresh 1080p" },
        { tag: "Exact / Lossless", value: "~2.7 FPS", sub: "2.72 FPS · 368 ms fresh 1080p" }
      ];
      res.viz = { kind: "fps", balancedFps: 5.12, losslessFps: 2.72 };
      res.appSteps = [
        "Download Arcane Desktop or the single portable bundle from Downloads.",
        "Follow the MiniCPM-o 5.5 guide to fetch the verified 10-file voice & vision pack (~23 GB).",
        "Start the live server (with audio/voice enabled) and test your webcam or microphone."
      ];
      res.cliSteps = [
        "Install the portable bundle / CLI from the Downloads page.",
        "Download and verify all 10 files with the command below.",
        "Launch audio + 24 kHz speech output via bin/arcane (--slots 1), as shown in the omni guide."
      ];
      res.command = "b70 pull minicpm-o-5.5 --omni";
      res.primaryLink = { label: "MiniCPM-o 5.5 guide", href: "learn/minicpm-o-55-omni.html" };
      res.secondaryLink = { label: "Downloads", href: "downloads.html" };
      res.detailsParagraphs = [
        "5.12 FPS (195.17 ms, OCR; 5.10 FPS photo) is fresh full-detail 1080p Balanced mode (FP16 LayerNorm). Exact / Lossless mode (FP32 LayerNorm, FP16 KV) runs at 2.72 FPS (367.99 ms) — 16-token outputs were bit-exact in both. Never mix Balanced and Lossless FPS!"
      ];
      res.detailsBullets = [
        "8K text prefill: 2,893.7 tok/s Lossless / 3,815.9 tok/s Balanced.",
        "Ready VRAM (fdinfo): 24.156 GiB (24.04 GiB engine log, 32.02 s load): thinker 19.71 GiB + picture_slab 128 MiB + vision 1,288 MiB + audio 687 MiB + tts 1,000 MiB + token2wav 1,060 MiB.",
        "Pinned pack: openbmb/MiniCPM-o-5_5-gguf rev 002d2dcc2976b2a8619b6ee9d8fd6e9898a9557b (22.97 GiB across 10 files, Apache-2.0). Audio in & 24 kHz speech out run through bin/arcane (--slots 1, no drafter), not plain b70."
      ];
      res.detailsLinks = [
        { label: "1080p FPS receipt", href: GITHUB_RESULTS + "scout1-scout3-multi-track-steve-b70s.md" },
        { label: "Text receipt", href: GITHUB_RESULTS + "minicpmo55-stage3c-abba.md" },
        { label: "4-tower realtime receipt", href: GITHUB_RESULTS + "arcane-v211-minicpm-o55-4tower-realtime-turind8.md" }
      ];
      return res;
    }

    /* deepseek-v41 on B70 */
    if (gpu.count === 6) {
      res.badgeTone = ram >= 32 ? "green" : "blue";
      res.badgeText = ram >= 32 ? "Ready to run" : "Runs · 32–64 GB+ RAM advised";
      res.verdict = "Yes — 6× Arc Pro B70 runs full DeepSeek V4.1 (748B) right on your cards!";
      res.summary = "192 GB of combined graphics memory holds DeepSeek V4.1 Flash 1214 (MIT license) without slow disk streaming." +
        (ram < 32 ? " Extra system RAM makes loading much smoother." : "");
      res.speedValue = "~48 words/sec (Exact) · ~75 (Balanced)";
      res.speedNote = "Measured on Linux 6× B70 (Exact = full precision; Balanced = faster, tiny rounding differences) — roughly 1–1.5 short paragraphs (~50 words) every second from a 748B model!";
      res.speedModes = [
        { tag: "Exact / Lossless", value: "~48 words/sec", sub: "62.9 tok/s (76.2 code) · FP16 KV" },
        { tag: "Balanced (faster)", value: "~75 words/sec", sub: "97.6 tok/s (124.4 code) · FP16 KV" }
      ];
      res.meterPct = speedToMeterPct(48);
      res.meterTone = "green";
      res.viz = { kind: "words", wps: 48, displayWps: "~48", shortLabel: "DeepSeek V4.1", label: "DeepSeek V4.1 Exact (~48 words/sec)" };
      var ds6 = makeBuilderSteps("DeepSeek V4.1 Flash 1214 (6 cards)", "downloads.html#release-v21-results", "Wait for the 6-card load check, then open /ui to confirm all 6 cards are active.", true);
      res.appSteps = ds6.appSteps;
      res.cliSteps = ds6.cliSteps;
      res.primaryLink = { label: "DeepSeek 1–6 card guide", href: "downloads.html#release-v21-results" };
      res.detailsBullets = [
        "Linux EP=6, UD-IQ2_XXS + MXFP8 + DSpark k=5, FP16 KV 32K mean: 62.9 tok/s Exact / Lossless (76.2 code) · 97.6 tok/s Balanced (124.4 code). 4K PP: 320.5 LL / 2,666 Bal (W38).",
        "Separate multi-user footnote: Wave-38 s64→s128 2M-context aggregate runs (1,205–1,248.6 tok/s) use lossy FP4 KV (890 B/tok) — not single-user FP16 KV speed.",
        "Also supports UD-Q3_K_XL and GSQ-RCO-IQ2_XXS on 6 cards."
      ];
      res.detailsLinks = [
        { label: "DeepSeek checks receipt", href: GITHUB_RESULTS + "2026-12-19-glimmer-deepseek.md" }
      ];
      return res;
    }

    if (gpu.count === 4) {
      res.badgeTone = "blue";
      res.badgeText = ram >= 64 ? "Fits (tight) · 4-card speed N/A" : "Tight · 64 GB+ RAM advised";
      res.verdict = "4× Arc Pro B70 can run DeepSeek V4.1 — speed check in progress for 4 cards.";
      res.summary = ram >= 64
        ? "128 GB of graphics memory plus 64 GB+ RAM gives ~192 GB total before OS overhead — enough for the compact 2-bit build (expect tight headroom)."
        : "With 128 GB graphics memory and " + ram + " GB RAM, larger builds will spill heavily — 64 GB+ RAM is strongly advised.";
      res.speedValue = "Speed check in progress (N/A on 4× B70)";
      res.speedNote = "Only our 6× B70 setup has a published DeepSeek V4.1 speed receipt (~48 Exact / ~75 Balanced words/sec).";
      res.viz = { kind: "na", label: "Exact 4× B70 DeepSeek V4.1 speed is not posted here yet (N/A)." };
      var ds4 = makeBuilderSteps("DeepSeek V4.1 Flash 1214 (4 cards)", "downloads.html#release-v21-results", "If experts spill to system RAM, add --no-drafter while checking stability.");
      res.appSteps = ds4.appSteps;
      res.cliSteps = ds4.cliSteps;
      res.primaryLink = { label: "DeepSeek 1–6 card guide", href: "downloads.html#release-v21-results" };
      res.altGoal = { id: "coding", label: "Try Qwen4 35B-A3B (~365 words/sec)" };
      res.detailsBullets = [
        "Supported quants on 4× B70: UD-IQ2_XXS and UD-Q3_K_XL.",
        "When experts stream from RAM or NVMe, Lossless DSpark is experimental and on hold — pass --no-drafter."
      ];
      return res;
    }

    /* 1x or 2x B70 on DeepSeek V4.1 */
    if (ram >= 64) {
      res.badgeTone = "blue";
      res.badgeText = "Fits by streaming from RAM";
      res.verdict = "Runs with your 64 GB+ RAM, though slower than a 6-card rig.";
      res.summary = "DeepSeek V4.1 (748B) is much larger than " + gpu.vram + " GB, so unused parts stream from your system RAM and SSD.";
      res.speedValue = "Varies by RAM & SSD (N/A on " + gpu.count + "× B70)";
      res.speedNote = "No single speed posted for 1–2 card streaming because RAM and SSD speed dominate.";
      res.viz = { kind: "na", label: "Streaming speed varies widely by RAM channels and NVMe SSD (N/A)." };
      var ds1 = makeBuilderSteps("DeepSeek V4.1 UD-IQ2_XXS (" + gpu.count + " card)", "downloads.html#release-v21-results", "Pass --no-drafter when streaming experts from RAM or NVMe.");
      res.appSteps = ds1.appSteps;
      res.cliSteps = ds1.cliSteps;
      res.primaryLink = { label: "DeepSeek 1–6 card guide", href: "downloads.html#release-v21-results" };
      res.altGoal = { id: "venus-agnes", label: "Switch to Fast big chat (~96–98 words/sec)" };
    } else if (ram === 32) {
      res.badgeTone = "blue";
      res.badgeText = "Very tight · heavy SSD streaming";
      res.verdict = "Very tight on 32 GB RAM — expect slow replies.";
      res.summary = "DeepSeek V4.1 (748B) barely squeezes alongside " + gpu.vram + " GB VRAM and 32 GB RAM, reading heavily from your SSD.";
      res.speedValue = "Varies by SSD (N/A on " + gpu.count + "× B70)";
      res.speedNote = "For snappy answers every day, Fast big chat (Venus 35B / Agnes 3.1) runs way faster right in card memory.";
      res.stepsMode = "single";
      res.appSteps = [
        "Try Venus 35B / Agnes 3.1 first — it fits right in your B70 at ~96–98 words/sec in typical chat (up to ~115–148 in repeated-text lab tests).",
        "If you still want to test DeepSeek V4.1, use UD-IQ2_XXS on a fast NVMe SSD.",
        "Pass --no-drafter when streaming experts from RAM or NVMe."
      ];
      res.primaryLink = { label: "DeepSeek 1–6 card guide", href: "downloads.html#release-v21-results" };
      res.altGoal = { id: "venus-agnes", label: "Switch to Fast big chat" };
    } else {
      res.badgeTone = "gray";
      res.badgeText = "Needs more RAM";
      res.verdict = "Not enough memory for DeepSeek V4.1 with " + ram + " GB RAM.";
      res.summary = "With " + gpu.vram + " GB graphics memory and " + ram + " GB system RAM, this giant 748B model won't fit smoothly. Pick Venus 35B / Agnes 3.1 or Ajax-9B instead!";
      res.speedValue = "Needs 64 GB+ RAM (or 4–6× B70)";
      res.speedNote = "Your B70 still runs Fast big chat (~96–98 words/sec typical chat) and Ajax-9B (~45 words/sec) effortlessly.";
      res.stepsMode = "single";
      res.appSteps = [
        "Click the button above to switch to Fast big chat (Venus 35B / Agnes 3.1) — fits right on 1 B70.",
        "Or pick Ajax-9B (~7 GB) for the lightest, easiest first chat.",
        "Upgrade to 64 GB+ RAM (or more B70 cards) if you want DeepSeek V4.1 later."
      ];
      res.primaryLink = { label: "Browse models that fit", href: "models/" };
      res.altGoal = { id: "venus-agnes", label: "Switch to Fast big chat" };
    }
    res.detailsBullets = [
      "UD-IQ2_XXS is listed for 1–6 cards; DSpark speculative drafting is only verified resident on 6× B70 (keep --no-drafter on hold when streaming)."
    ];
    res.detailsLinks = [
      { label: "DeepSeek checks receipt", href: GITHUB_RESULTS + "2026-12-19-glimmer-deepseek.md" }
    ];
    return res;
  }

  function el(doc, tag, attrs, children) {
    var node = doc.createElement(tag);
    if (attrs) {
      var keys = Object.keys(attrs);
      for (var i = 0; i < keys.length; i += 1) {
        var k = keys[i];
        var v = attrs[k];
        if (v === undefined || v === null || v === false) {
          continue;
        }
        if (k === "className") {
          node.className = String(v);
        } else if (k === "text") {
          node.textContent = String(v);
        } else if (k === "href") {
          node.setAttribute("href", String(v));
        } else if (k === "value") {
          node.setAttribute("value", String(v));
          node.value = String(v);
        } else if (k === "checked") {
          node.checked = Boolean(v);
          if (v) {
            node.setAttribute("checked", "checked");
          }
        } else if (k === "selected") {
          node.selected = Boolean(v);
          if (v) {
            node.setAttribute("selected", "selected");
          }
        } else if (k === "open") {
          if (v) {
            node.setAttribute("open", "open");
          }
        } else if (v === true) {
          node.setAttribute(k, "");
        } else {
          node.setAttribute(k, String(v));
        }
      }
    }
    if (children) {
      for (var j = 0; j < children.length; j += 1) {
        var c = children[j];
        if (c === null || c === undefined || c === false) {
          continue;
        }
        if (typeof c === "string" || typeof c === "number") {
          node.appendChild(doc.createTextNode(String(c)));
        } else {
          node.appendChild(c);
        }
      }
    }
    return node;
  }

  function clearNode(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function mountWidget(container, options) {
    var doc = (options && options.document) || (root && root.document);
    if (!doc || !container) {
      return null;
    }
    if (container.getAttribute("data-cmpcrt-mounted") === "1") {
      return null;
    }
    container.setAttribute("data-cmpcrt-mounted", "1");

    instanceCounter += 1;
    var uid = "cmpcrt-" + instanceCounter;
    var basePath = sanitizeBasePath(
      (options && options.basePath) || container.getAttribute("data-base-path") || ""
    );

    var initGpu = container.getAttribute("data-default-gpu") || "unknown";
    var initRam = parseInt(container.getAttribute("data-default-ram") || "16", 10);
    var initGoal = container.getAttribute("data-default-goal") || "ajax-9b";

    var state = {
      gpu: Object.prototype.hasOwnProperty.call(GPU_MAP, initGpu) ? initGpu : "unknown",
      ram: Object.prototype.hasOwnProperty.call(RAM_SET, initRam) ? initRam : 16,
      goal: Object.prototype.hasOwnProperty.call(GOAL_MAP, initGoal) ? initGoal : "ajax-9b",
      pathMode: "app"
    };

    var attrSyncHash = container.getAttribute("data-sync-hash");
    var syncHash = !(options && options.syncHash === false) && attrSyncHash !== "false";
    if (syncHash && root && root.location && typeof root.location.hash === "string") {
      var fromHash = parseHash(root.location.hash);
      if (fromHash.gpu) { state.gpu = fromHash.gpu; }
      if (fromHash.ram) { state.ram = fromHash.ram; }
      if (fromHash.goal) { state.goal = fromHash.goal; }
    }

    var activeTimer = null;
    function stopVizTimer() {
      if (activeTimer !== null) {
        if (root && typeof root.clearInterval === "function") {
          root.clearInterval(activeTimer);
        }
        activeTimer = null;
      }
    }

    function updateHashSafe() {
      if (!syncHash || !root || !root.history || typeof root.history.replaceState !== "function") {
        return;
      }
      try {
        var nextHash = buildHash(state);
        if (root.location && root.location.hash !== nextHash) {
          root.history.replaceState(root.history.state || null, "", nextHash);
        }
      } catch (_err) {
        /* Ignore in sandboxed or file:// contexts */
      }
    }

    var onHashChange = function () {
      if (!syncHash || !root || !root.location || typeof root.location.hash !== "string") {
        return;
      }
      var fromHash = parseHash(root.location.hash);
      if (!fromHash.gpu && !fromHash.ram && !fromHash.goal) {
        return;
      }
      if (fromHash.gpu) { state.gpu = fromHash.gpu; }
      if (fromHash.ram) { state.ram = fromHash.ram; }
      if (fromHash.goal) { state.goal = fromHash.goal; }
      syncControlValues();
      render();
    };
    if (syncHash && root && typeof root.addEventListener === "function") {
      root.addEventListener("hashchange", onHashChange);
    }

    /* ---- Build static shell ---- */
    var wrapper = el(doc, "section", {
      className: "cmpcrt",
      "aria-labelledby": uid + "-heading"
    });

    var header = el(doc, "div", { className: "cmpcrt-head" }, [
      el(doc, "p", { className: "cmpcrt-eyebrow", text: "10-second check · Private · Runs offline" }),
      el(doc, "h2", { className: "cmpcrt-title", id: uid + "-heading", text: "Can My PC Run This?" }),
      el(doc, "p", {
        className: "cmpcrt-sub",
        text: "Pick your graphics card, computer memory, and goal. Get an honest answer, everyday reading speed, and 3 simple steps."
      })
    ]);

    /* 1. Graphics card select */
    var gpuSelect = el(doc, "select", {
      className: "cmpcrt-select",
      id: uid + "-gpu",
      "aria-describedby": uid + "-gpu-tip"
    });
    GPU_GROUPS.forEach(function (group) {
      var og = el(doc, "optgroup", { label: group.label });
      group.items.forEach(function (item) {
        og.appendChild(el(doc, "option", {
          value: item.id,
          selected: item.id === state.gpu,
          text: item.name
        }));
      });
      gpuSelect.appendChild(og);
    });

    var gpuTip = el(doc, "p", { className: "cmpcrt-tip", id: uid + "-gpu-tip" }, [
      el(doc, "strong", { text: "Windows tip: " }),
      "press ",
      el(doc, "kbd", { text: "Ctrl" }),
      " + ",
      el(doc, "kbd", { text: "Shift" }),
      " + ",
      el(doc, "kbd", { text: "Esc" }),
      " → ",
      el(doc, "strong", { text: "Performance" }),
      " → ",
      el(doc, "strong", { text: "GPU" }),
      " to see your card name & memory."
    ]);

    var miniHelp = el(doc, "details", { className: "cmpcrt-mini-help" }, [
      el(doc, "summary", { text: "On a Mac, Linux, or have two graphics cards?" }),
      el(doc, "ul", null, [
        el(doc, "li", { text: "Mac: Apple menu → About This Mac → Chip or Graphics." }),
        el(doc, "li", { text: "Linux: open a terminal and type lspci | grep -iE 'vga|display|3d'." }),
        el(doc, "li", { text: "Laptop with GPU 0 + GPU 1? Pick the Intel Arc card if you have one." })
      ])
    ]);

    var gpuField = el(doc, "div", { className: "cmpcrt-field" }, [
      el(doc, "label", { className: "cmpcrt-label", "for": uid + "-gpu" }, [
        el(doc, "span", { className: "cmpcrt-step-num", "aria-hidden": "true", text: "1" }),
        "Graphics card"
      ]),
      gpuSelect,
      gpuTip,
      miniHelp
    ]);

    /* 2. System RAM radio pills */
    var ramInputs = {};
    var ramRow = el(doc, "div", { className: "cmpcrt-ram-row" });
    RAM_OPTIONS.forEach(function (opt) {
      var input = el(doc, "input", {
        type: "radio",
        name: uid + "-ram",
        value: String(opt.value),
        checked: opt.value === state.ram
      });
      ramInputs[opt.value] = input;
      ramRow.appendChild(el(doc, "label", { className: "cmpcrt-choice" }, [
        input,
        el(doc, "span", { className: "cmpcrt-ram-pill", text: opt.label })
      ]));
    });

    var ramField = el(doc, "fieldset", { className: "cmpcrt-field" }, [
      el(doc, "legend", { className: "cmpcrt-label" }, [
        el(doc, "span", { className: "cmpcrt-step-num", "aria-hidden": "true", text: "2" }),
        "Computer memory (RAM)"
      ]),
      ramRow
    ]);

    /* 3. Goal picker cards */
    var goalInputs = {};
    var goalList = el(doc, "div", { className: "cmpcrt-goal-list" });
    GOALS.forEach(function (g) {
      var input = el(doc, "input", {
        type: "radio",
        name: uid + "-goal",
        value: g.id,
        checked: g.id === state.goal
      });
      goalInputs[g.id] = input;
      goalList.appendChild(el(doc, "label", { className: "cmpcrt-choice" }, [
        input,
        el(doc, "span", { className: "cmpcrt-goal-card" }, [
          el(doc, "span", { className: "cmpcrt-goal-main" }, [
            el(doc, "span", { className: "cmpcrt-goal-title", text: g.title }),
            el(doc, "span", { className: "cmpcrt-goal-sub", text: g.sub })
          ]),
          el(doc, "span", { className: "cmpcrt-goal-dot", "aria-hidden": "true" })
        ])
      ]));
    });

    var goalField = el(doc, "fieldset", { className: "cmpcrt-field" }, [
      el(doc, "legend", { className: "cmpcrt-label" }, [
        el(doc, "span", { className: "cmpcrt-step-num", "aria-hidden": "true", text: "3" }),
        "What do you want to do?"
      ]),
      goalList
    ]);

    var controls = el(doc, "div", { className: "cmpcrt-controls" }, [gpuField, ramField, goalField]);
    var srAnnouncer = el(doc, "div", {
      className: "cmpcrt-sr-only",
      role: "status",
      "aria-live": "polite",
      "aria-atomic": "true"
    });
    var resultPane = el(doc, "div", {
      className: "cmpcrt-result"
    });
    var grid = el(doc, "div", { className: "cmpcrt-grid" }, [controls, resultPane]);
    var footer = el(doc, "div", {
      className: "cmpcrt-foot",
      text: "Zero data leaves your browser. Untested cards always say N/A until real hardware receipts land."
    });

    wrapper.appendChild(header);
    wrapper.appendChild(srAnnouncer);
    wrapper.appendChild(grid);
    wrapper.appendChild(footer);
    clearNode(container);
    container.appendChild(wrapper);

    function syncControlValues() {
      gpuSelect.value = state.gpu;
      RAM_OPTIONS.forEach(function (opt) {
        ramInputs[opt.value].checked = (opt.value === state.ram);
      });
      GOALS.forEach(function (g) {
        goalInputs[g.id].checked = (g.id === state.goal);
      });
    }

    function copyTextSafe(text, statusEl, defaultLabel, okLabel, onFail) {
      if (root && root.navigator && root.navigator.clipboard && typeof root.navigator.clipboard.writeText === "function") {
        root.navigator.clipboard.writeText(text).then(function () {
          statusEl.textContent = okLabel;
        }).catch(function () {
          statusEl.textContent = defaultLabel;
          if (typeof onFail === "function") { onFail(text); }
        });
      } else {
        statusEl.textContent = defaultLabel;
        if (typeof onFail === "function") { onFail(text); }
      }
    }

    function buildVisualizer(viz) {
      if (!viz) {
        return null;
      }
      if (viz.kind === "na") {
        return el(doc, "div", { className: "cmpcrt-viz" }, [
          el(doc, "p", { className: "cmpcrt-viz-caption", text: viz.label })
        ]);
      }

      if (viz.kind === "fps") {
        var balBar = el(doc, "span", { className: "cmpcrt-viz-bar is-fast" });
        var exactBar = el(doc, "span", { className: "cmpcrt-viz-bar" });
        var balTxt = el(doc, "span", { text: "5.12 fps" });
        var exactTxt = el(doc, "span", { text: "2.72 fps" });
        var cap = el(doc, "p", { className: "cmpcrt-viz-caption" });
        var replayBtn = el(doc, "button", { type: "button", className: "cmpcrt-viz-btn", text: "Play 2s pace" });

        function setStaticFps() {
          balBar.style.width = "100%";
          exactBar.style.width = Math.round((viz.losslessFps / viz.balancedFps) * 100) + "%";
          cap.textContent = REDUCED_MOTION
            ? "Static comparison (reduced motion enabled): Balanced checks ~5 fresh 1080p frames/sec vs ~2.7 in Exact mode."
            : "Each bar shows relative pace per second of fresh full-detail 1080p video frames (Balanced vs Exact).";
        }
        setStaticFps();

        replayBtn.addEventListener("click", function () {
          stopVizTimer();
          if (REDUCED_MOTION || !root || typeof root.setInterval !== "function") {
            setStaticFps();
            return;
          }
          var start = Date.now();
          replayBtn.textContent = "Replay 2s pace";
          cap.textContent = "Simulated 2-second clip running…";
          activeTimer = root.setInterval(function () {
            var elapsedSec = (Date.now() - start) / 1000;
            var clamped = elapsedSec >= 2 ? 2 : elapsedSec;
            var bFrames = Math.floor(clamped * viz.balancedFps);
            var eFrames = Math.floor(clamped * viz.losslessFps);
            balBar.style.width = Math.min(100, (bFrames / 10) * 100) + "%";
            exactBar.style.width = Math.min(100, (eFrames / 10) * 100) + "%";
            balTxt.textContent = pluralFrame(bFrames);
            exactTxt.textContent = pluralFrame(eFrames);
            cap.textContent = "Simulated 2-second clip: " + bFrames + " Balanced vs " + eFrames + " Exact fresh 1080p " + (eFrames === 1 ? "frame." : "frames.");
            if (clamped >= 2) {
              stopVizTimer();
              balTxt.textContent = "10 frames / 2s";
              exactTxt.textContent = "5 frames / 2s";
              cap.textContent = "Finished 2-second clip: 10 Balanced vs 5 Exact fresh 1080p frames.";
              srAnnouncer.textContent = "2-second frame-pace preview finished: 10 Balanced frames vs 5 Exact frames.";
            }
          }, 80);
        });

        var fpsHeadChildren = [el(doc, "p", { className: "cmpcrt-viz-title", text: "1080p frame-pace preview" })];
        if (!REDUCED_MOTION) {
          fpsHeadChildren.push(replayBtn);
        }

        return el(doc, "div", { className: "cmpcrt-viz" }, [
          el(doc, "div", { className: "cmpcrt-viz-head" }, fpsHeadChildren),
          el(doc, "div", { className: "cmpcrt-viz-lanes", "aria-hidden": "true" }, [
            el(doc, "div", { className: "cmpcrt-viz-lane" }, [
              el(doc, "div", { className: "cmpcrt-viz-lane-head" }, [
                el(doc, "span", { text: "Balanced" }),
                el(doc, "span", { className: "cmpcrt-viz-lane-count" }, [balTxt])
              ]),
              el(doc, "div", { className: "cmpcrt-viz-track" }, [balBar])
            ]),
            el(doc, "div", { className: "cmpcrt-viz-lane" }, [
              el(doc, "div", { className: "cmpcrt-viz-lane-head" }, [
                el(doc, "span", { text: "Exact" }),
                el(doc, "span", { className: "cmpcrt-viz-lane-count" }, [exactTxt])
              ]),
              el(doc, "div", { className: "cmpcrt-viz-track" }, [exactBar])
            ])
          ]),
          cap
        ]);
      }

      /* Typing-speed race: human ~4 words/sec vs model wps */
      var humanBar = el(doc, "span", { className: "cmpcrt-viz-bar is-human" });
      var aiBar = el(doc, "span", { className: "cmpcrt-viz-bar is-fast" });
      var humanCount = el(doc, "span", { className: "cmpcrt-viz-lane-count", text: "~4 w/s" });
      var aiCount = el(doc, "span", { className: "cmpcrt-viz-lane-count", text: (viz.displayWps || ("~" + viz.wps)) + " w/s" });
      var humanSample = el(doc, "p", { className: "cmpcrt-viz-sample" });
      var aiSample = el(doc, "p", { className: "cmpcrt-viz-sample" });
      var vizCap = el(doc, "p", { className: "cmpcrt-viz-caption" });
      var playBtn = el(doc, "button", { type: "button", className: "cmpcrt-viz-btn", text: "Play speed demo" });
      var previewWords = SAMPLE_WORDS.slice(0, 24);
      var total = previewWords.length;

      function renderProgress(sec) {
        var hWords = Math.min(total, Math.max(0, Math.round(sec * HUMAN_READ_WPS)));
        var aWords = Math.min(total, Math.max(0, Math.round(sec * viz.wps)));
        humanBar.style.width = Math.round((hWords / total) * 100) + "%";
        aiBar.style.width = Math.round((aWords / total) * 100) + "%";
        humanSample.textContent = previewWords.slice(0, hWords).join(" ");
        aiSample.textContent = previewWords.slice(0, aWords).join(" ");
        humanCount.textContent = hWords + "/" + total;
        aiCount.textContent = aWords + "/" + total;
      }

      var ratio = Math.max(1, Math.round(viz.wps / HUMAN_READ_WPS));
      var trueHumanPct = Math.max(4, Math.round((HUMAN_READ_WPS / viz.wps) * 100));
      if (REDUCED_MOTION) {
        humanBar.style.width = trueHumanPct + "%";
        aiBar.style.width = "100%";
        humanSample.textContent = previewWords.slice(0, 4).join(" ") + " ...";
        aiSample.textContent = previewWords.join(" ");
        vizCap.textContent = "Animation paused (reduced motion). About " + ratio + "× faster than average human reading (~4 words/sec).";
      } else {
        humanBar.style.width = trueHumanPct + "%";
        aiBar.style.width = "100%";
        humanSample.textContent = previewWords.slice(0, 4).join(" ") + " ...";
        aiSample.textContent = previewWords.join(" ");
        vizCap.textContent = "In 1 second: you read ~4 words while AI writes " + (viz.displayWps || ("~" + viz.wps)) + " words (~" + ratio + "× faster). Press Play to race 24 words.";
      }

      playBtn.addEventListener("click", function () {
        stopVizTimer();
        if (REDUCED_MOTION || !root || typeof root.setInterval !== "function") {
          renderProgress(total / HUMAN_READ_WPS);
          vizCap.textContent = "Static view (reduced motion): AI finishes ~" + ratio + "× faster than ~4 words/sec reading.";
          return;
        }
        var start = Date.now();
        playBtn.textContent = "Replay demo";
        vizCap.textContent = "Racing 24 words at ~4 words/sec reading vs " + (viz.displayWps || ("~" + viz.wps)) + " words/sec AI…";
        renderProgress(0);
        activeTimer = root.setInterval(function () {
          var elapsedSec = (Date.now() - start) / 1000;
          renderProgress(elapsedSec);
          if (elapsedSec * HUMAN_READ_WPS >= total) {
            stopVizTimer();
            vizCap.textContent = "Finished! AI wrote all 24 words ~" + ratio + "× faster than ~4 words/sec reading.";
            srAnnouncer.textContent = "Speed demo finished: AI wrote 24 words about " + ratio + " times faster than reading pace.";
          }
        }, 50);
      });

      return el(doc, "div", { className: "cmpcrt-viz" }, [
        el(doc, "div", { className: "cmpcrt-viz-head" }, [
          el(doc, "p", { className: "cmpcrt-viz-title", text: "Feel the speed vs reading pace" }),
          playBtn
        ]),
        el(doc, "div", { className: "cmpcrt-viz-lanes", "aria-hidden": "true" }, [
          el(doc, "div", { className: "cmpcrt-viz-lane" }, [
            el(doc, "div", { className: "cmpcrt-viz-lane-head" }, [
              el(doc, "span", { text: "You reading" }),
              humanCount
            ]),
            el(doc, "div", { className: "cmpcrt-viz-track" }, [humanBar]),
            humanSample
          ]),
          el(doc, "div", { className: "cmpcrt-viz-lane" }, [
            el(doc, "div", { className: "cmpcrt-viz-lane-head" }, [
              el(doc, "span", { text: viz.shortLabel || "AI reply" }),
              aiCount
            ]),
            el(doc, "div", { className: "cmpcrt-viz-track" }, [aiBar]),
            aiSample
          ])
        ]),
        vizCap
      ]);
    }

    function render(focusTarget) {
      stopVizTimer();
      var info = evaluateFit(state.gpu, state.ram, state.goal);
      clearNode(resultPane);

      /* Update single quiet screen-reader status announcer */
      srAnnouncer.textContent = info.badgeText + ". " + info.verdict + " " + info.speedValue;

      /* Badge row */
      resultPane.appendChild(el(doc, "div", { className: "cmpcrt-badge-row" }, [
        el(doc, "span", {
          className: "cmpcrt-badge cmpcrt-badge-" + info.badgeTone,
          text: info.badgeText
        }),
        el(doc, "span", {
          className: "cmpcrt-hw-pill",
          text: info.gpu.shortName + " · " + (state.ram === 64 ? "64 GB+" : state.ram + " GB") + " RAM"
        })
      ]));

      /* Verdict + plain summary */
      var verdictEl = el(doc, "h3", { className: "cmpcrt-verdict", tabindex: "-1", text: info.verdict });
      resultPane.appendChild(verdictEl);
      resultPane.appendChild(el(doc, "p", { className: "cmpcrt-summary", text: info.summary }));

      /* Human speed box */
      var speedBox = el(doc, "div", {
        className: "cmpcrt-speed-box is-" + info.badgeTone
      }, [
        el(doc, "p", { className: "cmpcrt-speed-kicker", text: info.speedLabel }),
        el(doc, "p", { className: "cmpcrt-speed-value", text: info.speedValue }),
        el(doc, "p", { className: "cmpcrt-speed-note", text: info.speedNote })
      ]);

      if (info.speedModes && info.speedModes.length > 0) {
        var modesGrid = el(doc, "div", { className: "cmpcrt-speed-modes" });
        info.speedModes.forEach(function (m) {
          modesGrid.appendChild(el(doc, "div", { className: "cmpcrt-mode-tile" }, [
            el(doc, "span", { className: "cmpcrt-mode-tag", text: m.tag }),
            el(doc, "span", { className: "cmpcrt-mode-val", text: m.value }),
            el(doc, "span", { className: "cmpcrt-mode-sub", text: m.sub })
          ]));
        });
        speedBox.appendChild(modesGrid);
      }

      if (info.meterPct > 0) {
        var fill = el(doc, "span", {
          className: "cmpcrt-meter-fill" + (info.meterTone === "blue" ? " is-blue" : "")
        });
        fill.style.width = info.meterPct + "%";
        speedBox.appendChild(el(doc, "div", {
          className: "cmpcrt-meter",
          role: "img",
          "aria-label": "Relative speed meter compared with human reading pace"
        }, [fill]));
        speedBox.appendChild(el(doc, "div", { className: "cmpcrt-meter-labels" }, [
          el(doc, "span", { text: "Reading pace (~4 words/sec)" }),
          el(doc, "span", { text: "Instant feel" })
        ]));
      }

      var vizNode = buildVisualizer(info.viz);
      if (vizNode) {
        speedBox.appendChild(vizNode);
      }
      resultPane.appendChild(speedBox);

      /* Alternate suggestion pill when tight / won't fit */
      if (info.altGoal) {
        var altBtn = el(doc, "button", {
          type: "button",
          className: "cmpcrt-btn is-secondary",
          text: info.altGoal.label
        });
        altBtn.addEventListener("click", function () {
          state.goal = info.altGoal.id;
          syncControlValues();
          updateHashSafe();
          render("verdict");
        });
        resultPane.appendChild(el(doc, "div", { className: "cmpcrt-alt-box" }, [
          el(doc, "span", { text: "Want something smoother right away?" }),
          altBtn
        ]));
      }

      /* 3-step recommendation */
      var stepsHead = el(doc, "div", { className: "cmpcrt-steps-head" }, [
        el(doc, "h4", { className: "cmpcrt-steps-title", text: "Your 3 simple steps" })
      ]);

      var showCli = (info.stepsMode === "dual" && state.pathMode === "cli");
      var appToggle = null;
      var cliToggle = null;
      if (info.stepsMode === "dual") {
        appToggle = el(doc, "button", {
          type: "button",
          className: "cmpcrt-path-btn",
          "aria-pressed": showCli ? "false" : "true",
          text: "Desktop app"
        });
        cliToggle = el(doc, "button", {
          type: "button",
          className: "cmpcrt-path-btn",
          "aria-pressed": showCli ? "true" : "false",
          text: "Terminal (CLI)"
        });
        appToggle.addEventListener("click", function () {
          state.pathMode = "app";
          render("path-app");
        });
        cliToggle.addEventListener("click", function () {
          state.pathMode = "cli";
          render("path-cli");
        });
        stepsHead.appendChild(el(doc, "div", { className: "cmpcrt-path-toggle", role: "group", "aria-label": "Setup style" }, [appToggle, cliToggle]));
      }

      var activeSteps = showCli ? info.cliSteps : info.appSteps;
      var ol = el(doc, "ol", { className: "cmpcrt-steps", role: "list" });
      for (var i = 0; i < activeSteps.length; i += 1) {
        ol.appendChild(el(doc, "li", null, [
          el(doc, "span", { className: "cmpcrt-ol-num", "aria-hidden": "true", text: String(i + 1) }),
          el(doc, "span", { text: activeSteps[i] })
        ]));
      }

      var stepsWrap = el(doc, "div", { className: "cmpcrt-steps-wrap" }, [stepsHead, ol]);

      if (showCli && info.command) {
        var hasAndAnd = info.command.indexOf(" && ") !== -1;
        if (hasAndAnd) {
          stepsWrap.appendChild(el(doc, "p", { className: "cmpcrt-cmd-label", text: "Linux / macOS / Windows cmd:" }));
        }
        var copyBtn = el(doc, "button", { type: "button", className: "cmpcrt-copy-btn", text: "Copy" });
        copyBtn.addEventListener("click", function () {
          copyTextSafe(info.command, copyBtn, "Select text", "Copied!");
          if (root && typeof root.setTimeout === "function") {
            root.setTimeout(function () {
              copyBtn.textContent = "Copy";
            }, 1800);
          }
        });
        stepsWrap.appendChild(el(doc, "div", { className: "cmpcrt-cmd-box" }, [
          el(doc, "pre", null, [el(doc, "code", { text: info.command })]),
          copyBtn
        ]));

        if (hasAndAnd) {
          var psCmd = info.command.split(" && ").join("\n");
          var psCopyBtn = el(doc, "button", { type: "button", className: "cmpcrt-copy-btn", text: "Copy" });
          psCopyBtn.addEventListener("click", function () {
            copyTextSafe(psCmd, psCopyBtn, "Select text", "Copied!");
            if (root && typeof root.setTimeout === "function") {
              root.setTimeout(function () {
                psCopyBtn.textContent = "Copy";
              }, 1800);
            }
          });
          stepsWrap.appendChild(el(doc, "p", { className: "cmpcrt-cmd-label", text: "Windows PowerShell 5.1 (run each line separately):" }));
          stepsWrap.appendChild(el(doc, "div", { className: "cmpcrt-cmd-box" }, [
            el(doc, "pre", null, [el(doc, "code", { text: psCmd })]),
            psCopyBtn
          ]));
        }
      }

      /* Actions: primary link, optional secondary link, and share-link button */
      var shareStatus = el(doc, "span", { className: "cmpcrt-share-status", "aria-live": "polite" });
      var fallbackBoxWrap = el(doc, "div");
      var shareBtn = el(doc, "button", { type: "button", className: "cmpcrt-btn is-secondary", text: "Copy share link" });
      shareBtn.addEventListener("click", function () {
        updateHashSafe();
        var shareUrl = buildHash(state);
        if (root && root.location && typeof root.location.href === "string") {
          var base = root.location.href.split("#")[0];
          shareUrl = base + buildHash(state);
        }
        copyTextSafe(shareUrl, shareStatus, "Copy this link:", "Share link copied!", function (urlText) {
          clearNode(fallbackBoxWrap);
          var input = el(doc, "input", {
            type: "text",
            readonly: true,
            className: "cmpcrt-share-fallback",
            "aria-label": "Shareable link",
            value: urlText
          });
          fallbackBoxWrap.appendChild(input);
          if (typeof input.select === "function") { input.select(); }
        });
      });

      var actions = el(doc, "div", { className: "cmpcrt-actions" }, [
        el(doc, "a", {
          className: "cmpcrt-btn",
          href: safeHref(basePath, info.primaryLink.href),
          text: info.primaryLink.label
        })
      ]);
      if (info.secondaryLink) {
        actions.appendChild(el(doc, "a", {
          className: "cmpcrt-btn is-secondary",
          href: safeHref(basePath, info.secondaryLink.href),
          text: info.secondaryLink.label
        }));
      }
      actions.appendChild(shareBtn);
      actions.appendChild(shareStatus);
      stepsWrap.appendChild(actions);
      stepsWrap.appendChild(fallbackBoxWrap);

      resultPane.appendChild(stepsWrap);

      /* Restore focus when a button triggered re-render */
      if (focusTarget === "path-app" && appToggle && typeof appToggle.focus === "function") {
        appToggle.focus();
      } else if (focusTarget === "path-cli" && cliToggle && typeof cliToggle.focus === "function") {
        cliToggle.focus();
      } else if (focusTarget === "verdict" && typeof verdictEl.focus === "function") {
        verdictEl.focus();
      }

      /* Collapsible technical details & receipts (closed by default) */
      if (info.detailsParagraphs.length > 0 || info.detailsBullets.length > 0 || info.detailsLinks.length > 0) {
        var detailsBody = el(doc, "div", { className: "cmpcrt-details-body" });
        info.detailsParagraphs.forEach(function (p) {
          detailsBody.appendChild(el(doc, "p", { text: p }));
        });
        if (info.detailsBullets.length > 0) {
          var ul = el(doc, "ul");
          info.detailsBullets.forEach(function (b) {
            ul.appendChild(el(doc, "li", { text: b }));
          });
          detailsBody.appendChild(ul);
        }
        if (info.detailsLinks.length > 0) {
          var lp = el(doc, "p", null, [el(doc, "strong", { text: "Receipts & links: " })]);
          info.detailsLinks.forEach(function (lnk, idx) {
            if (idx > 0) {
              lp.appendChild(doc.createTextNode(" · "));
            }
            var aAttrs = {
              href: safeHref(basePath, lnk.href),
              text: lnk.label
            };
            if (lnk.href.indexOf("https://") === 0) {
              aAttrs.rel = "noopener noreferrer";
            }
            lp.appendChild(el(doc, "a", aAttrs));
          });
          detailsBody.appendChild(lp);
        }
        resultPane.appendChild(el(doc, "details", { className: "cmpcrt-details" }, [
          el(doc, "summary", { text: "Technical details, exact speeds & receipts" }),
          detailsBody
        ]));
      }
    }

    /* Wire up inputs */
    gpuSelect.addEventListener("change", function () {
      if (Object.prototype.hasOwnProperty.call(GPU_MAP, gpuSelect.value)) {
        state.gpu = gpuSelect.value;
        updateHashSafe();
        render();
      }
    });

    RAM_OPTIONS.forEach(function (opt) {
      ramInputs[opt.value].addEventListener("change", function () {
        if (ramInputs[opt.value].checked) {
          state.ram = opt.value;
          updateHashSafe();
          render();
        }
      });
    });

    GOALS.forEach(function (g) {
      goalInputs[g.id].addEventListener("change", function () {
        if (goalInputs[g.id].checked) {
          state.goal = g.id;
          updateHashSafe();
          render();
        }
      });
    });

    render();
    return {
      getState: function () { return { gpu: state.gpu, ram: state.ram, goal: state.goal, pathMode: state.pathMode }; },
      setState: function (patch) {
        if (!patch) { return; }
        if (patch.gpu && Object.prototype.hasOwnProperty.call(GPU_MAP, patch.gpu)) { state.gpu = patch.gpu; }
        if (patch.ram !== undefined && patch.ram !== null) {
          var parsedRam = parseInt(String(patch.ram), 10);
          if (Object.prototype.hasOwnProperty.call(RAM_SET, parsedRam)) { state.ram = parsedRam; }
        }
        if (patch.goal && Object.prototype.hasOwnProperty.call(GOAL_MAP, patch.goal)) { state.goal = patch.goal; }
        if (patch.pathMode === "app" || patch.pathMode === "cli") { state.pathMode = patch.pathMode; }
        syncControlValues();
        updateHashSafe();
        render();
      },
      destroy: function () {
        stopVizTimer();
        if (syncHash && root && typeof root.removeEventListener === "function") {
          root.removeEventListener("hashchange", onHashChange);
        }
        clearNode(container);
        container.removeAttribute("data-cmpcrt-mounted");
      }
    };
  }

  function autoMountAll(docOverride) {
    var doc = docOverride || (root && root.document);
    if (!doc || typeof doc.querySelectorAll !== "function") {
      return [];
    }
    var nodes = doc.querySelectorAll("[data-arcane-fit-widget]");
    var mounted = [];
    for (var i = 0; i < nodes.length; i += 1) {
      var inst = mountWidget(nodes[i], { document: doc });
      if (inst) {
        mounted.push(inst);
      }
    }
    return mounted;
  }

  var api = {
    GPU_GROUPS: GPU_GROUPS,
    GPU_MAP: GPU_MAP,
    RAM_OPTIONS: RAM_OPTIONS,
    GOALS: GOALS,
    UNTESTED_SPEED_TEXT: UNTESTED_SPEED_TEXT,
    sanitizeBasePath: sanitizeBasePath,
    safeHref: safeHref,
    parseHash: parseHash,
    buildHash: buildHash,
    evaluateFit: evaluateFit,
    mountWidget: mountWidget,
    autoMountAll: autoMountAll
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.ArcaneFitWidget = api;
    if (root.document) {
      if (root.document.readyState === "loading") {
        root.document.addEventListener("DOMContentLoaded", function () {
          autoMountAll(root.document);
        });
      } else {
        autoMountAll(root.document);
      }
    }
  }
}(typeof window !== "undefined" ? window : (typeof globalThis !== "undefined" ? globalThis : this)));
