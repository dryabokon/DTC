/* Light / dark theme: the choice is remembered; the first visit follows the system setting. */
(function () {
  var KEY = 'report-theme', root = document.documentElement;
  function apply(t) {
    root.setAttribute('data-theme', t);
    var b = document.getElementById('theme');
    if (b) { b.textContent = '◐ ' + (t === 'dark' ? 'Light' : 'Dark'); b.setAttribute('aria-label', 'Switch to ' + (t === 'dark' ? 'light' : 'dark') + ' theme'); }
  }
  var forced = (location.search.match(/[?&]theme=(light|dark)/) || [])[1];  // ?theme=dark - for links and screenshots
  var saved = null;
  try { saved = localStorage.getItem(KEY); } catch (e) {}
  apply(forced || saved || (window.matchMedia && matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));
  document.addEventListener('DOMContentLoaded', function () {
    apply(root.getAttribute('data-theme'));
    var b = document.getElementById('theme');
    if (b) b.onclick = function () {
      var t = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      apply(t);
      try { localStorage.setItem(KEY, t); } catch (e) {}
      document.dispatchEvent(new CustomEvent('report:theme', {detail: {theme: t}}));
    };
    // tabs: #tab-<id> in the URL picks one; the others are hidden (without JS all stay visible)
    var tabs = [].slice.call(document.querySelectorAll('.tabs a[role="tab"]'));
    if (!tabs.length) return;
    function show(id) {
      var hit = tabs.filter(function (a) { return a.getAttribute('aria-controls') === id; })[0] || tabs[0];
      tabs.forEach(function (a) {
        var on = a === hit, p = document.getElementById(a.getAttribute('aria-controls'));
        a.setAttribute('aria-selected', on); a.tabIndex = on ? 0 : -1; if (p) p.hidden = !on;
      });
      document.dispatchEvent(new CustomEvent('report:tab', {detail: {id: hit.getAttribute('aria-controls').slice(4)}}));
    }
    tabs.forEach(function (a, i) {
      a.addEventListener('keydown', function (ev) {
        var d = ev.key === 'ArrowRight' ? 1 : ev.key === 'ArrowLeft' ? -1 : 0;
        if (d) { var n = tabs[(i + d + tabs.length) % tabs.length]; n.focus(); n.click(); ev.preventDefault(); }
      });
    });
    window.addEventListener('hashchange', function () { show(location.hash.slice(1)); });
    show(location.hash.slice(1));
  });
})();
