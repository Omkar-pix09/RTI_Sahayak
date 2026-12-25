// Optional voice input using the browser Web Speech API (no external services).
// Any button with `data-voice-target="#input-id"` automatically toggles
// speech-to-text in the active site language (en-IN, hi-IN, mr-IN).
// Gracefully hides itself in browsers without SpeechRecognition support.
(function () {
  var SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  var LOCALE_BY_LANG = {
    en: 'en-IN',
    hi: 'hi-IN',
    mr: 'mr-IN',
  };

  var activeRecognition = null;
  var activeButton = null;

  function setStatus(btn, message, isError) {
    var statusId = btn.getAttribute('data-voice-status');
    var el = statusId ? document.getElementById(statusId) : null;
    if (!el) return;
    if (!message) {
      el.textContent = '';
      el.classList.add('hidden');
      return;
    }
    el.textContent = message;
    el.classList.remove('hidden');
    el.classList.toggle('text-[#93000a]', !!isError);
    el.classList.toggle('text-on-surface-variant', !isError);
  }

  function resetButton(btn) {
    if (!btn) return;
    btn.setAttribute('aria-pressed', 'false');
    btn.classList.remove('bg-[#FDECEA]', 'text-[#93000a]', 'border-[#93000a]');
    var icon = btn.querySelector('.material-symbols-outlined');
    if (icon) icon.textContent = 'mic';
  }

  function stopActive() {
    if (activeRecognition) {
      try { activeRecognition.stop(); } catch (e) {}
    }
    resetButton(activeButton);
    activeRecognition = null;
    activeButton = null;
  }

  function startForButton(btn) {
    var targetSel = btn.getAttribute('data-voice-target');
    var target = targetSel ? document.querySelector(targetSel) : null;
    if (!target || !SpeechRecognition) return;

    if (activeButton === btn) {
      stopActive();
      setStatus(btn, '', false);
      return;
    }
    if (activeButton) {
      stopActive();
    }

    var lang = window.RTISahayakI18n ? window.RTISahayakI18n.getLanguage() : 'en';
    var recognition = new SpeechRecognition();
    recognition.lang = LOCALE_BY_LANG[lang] || 'en-IN';
    recognition.interimResults = false;
    recognition.continuous = false;
    recognition.maxAlternatives = 1;

    activeRecognition = recognition;
    activeButton = btn;
    btn.setAttribute('aria-pressed', 'true');
    btn.classList.add('bg-[#FDECEA]', 'text-[#93000a]', 'border-[#93000a]');
    var icon = btn.querySelector('.material-symbols-outlined');
    if (icon) icon.textContent = 'mic_off';
    setStatus(btn, 'Listening... speak now (' + recognition.lang + ')', false);

    recognition.onresult = function (event) {
      var transcript = '';
      for (var i = event.resultIndex; i < event.results.length; i++) {
        if (event.results[i][0] && event.results[i][0].transcript) {
          transcript += event.results[i][0].transcript;
        }
      }
      transcript = transcript.trim();
      if (transcript) {
        var existing = target.value.trim();
        target.value = existing ? (existing + ' ' + transcript) : transcript;
        target.dispatchEvent(new Event('input', { bubbles: true }));
        target.focus();
      }
      setStatus(btn, transcript ? 'Voice input added.' : '', false);
    };

    recognition.onerror = function (event) {
      var msg = 'Voice input failed. Please type instead.';
      if (event.error === 'not-allowed' || event.error === 'service-not-allowed') {
        msg = 'Microphone permission was denied. Allow mic access in your browser to use voice input.';
      } else if (event.error === 'no-speech') {
        msg = 'No speech detected. Try again and speak closer to the mic.';
      } else if (event.error === 'network') {
        msg = 'Voice recognition needs an internet connection in this browser.';
      }
      setStatus(btn, msg, true);
      resetButton(btn);
      activeRecognition = null;
      activeButton = null;
    };

    recognition.onend = function () {
      if (activeButton === btn) {
        resetButton(btn);
        activeRecognition = null;
        activeButton = null;
      }
    };

    try {
      recognition.start();
    } catch (e) {
      setStatus(btn, 'Could not start microphone. Please type instead.', true);
      stopActive();
    }
  }

  function init() {
    var buttons = document.querySelectorAll('[data-voice-target]');
    if (!SpeechRecognition) {
      buttons.forEach(function (btn) {
        btn.classList.add('hidden');
        btn.disabled = true;
      });
      return;
    }
    buttons.forEach(function (btn) {
      if (btn.getAttribute('data-voice-bound') === '1') return;
      btn.setAttribute('data-voice-bound', '1');
      btn.addEventListener('click', function () { startForButton(btn); });
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
  window.RTISahayakVoice = { supported: !!SpeechRecognition, init: init, stop: stopActive };
})();
