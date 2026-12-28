// Đúng / Sai ratings (manual), timed top-1 sampling (auto) and the ZIP export (see app/inc/eval_log.h).
// Runs after the page script in app_io.c and uses its $ (getElementById) and S (last /state).
// The ratings live in the memory of this page: reloading it loses them.
(() => {
  const HISTORY = 24;        // frames kept per rating, ~5 s
  const IMG = 96, GRAY = IMG * IMG;
  const TIMEOUT_MS = 6000;
  const ZIP_MAX_ENTRIES = 0xfffe, ZIP_MAX_BYTES = 0xffffffff;
  const TESTER_KEY = 'handsign.eval.tester', DEFAULT_TESTER = 'nguyen';
  const NONE = 'NONE';
  const MODES = ['Số', 'Tiếng Việt (Telex)', 'Tiếng Việt', 'Tiếng Anh'];
  const NAMES = {XAC_NHAN: 'Xác nhận', XOA: 'Xoá', KHOANG_TRANG: 'Khoảng trắng', NONE: 'Không có tay'};
  const COMMANDS = ['XAC_NHAN', 'XOA', 'KHOANG_TRANG'];

  // Auto mode: after PREP_S seconds the page takes the newest frame every gap ms and scores its top-1
  // (after the mode filter, what the board would type) against the chosen sign. No Đúng / Sai clicks.
  const AUTO_KEY = 'handsign.eval.auto';
  const PREP_S = 5, MIN_GAP = 200, MAX_GAP = 5000, DEFAULT_GAP = 500;
  const MAX_SAMPLES = 200, DEFAULT_SAMPLES = 28;
  const MAX_RETRY = 40;       // frame requests in a row that bring nothing new before a run gives up

  const log = [];
  let info = null, loading = false, busy = false, saved = true, mode = -1, unsavedCount = 0;
  let method = 'manual', perSign = DEFAULT_SAMPLES, gapMs = DEFAULT_GAP, run = null, runs = 0, actx = null;

  const name = l => NAMES[l] || l;
  const say = text => { $('em').textContent = text; };
  const el = id => $(id) || null;
  const tr = (k, fallback) => (typeof L === 'function' ? L(k) : fallback);
  const isAuto = e => e.method === 'auto';
  const ofMethod = m => log.filter(e => isAuto(e) === (m === 'auto'));
  const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
  const clampInt = (v, lo, hi, fallback) => {
    if (v === '' || v === null || v === undefined) return fallback;
    const n = Math.round(Number(v));
    return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : fallback;
  };

  async function get(url) {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), TIMEOUT_MS);
    try {
      const r = await fetch(url, {signal: ctl.signal});
      if (!r.ok) throw Object.assign(new Error(url + ': HTTP ' + r.status), {status: r.status});
      return new Uint8Array(await r.arrayBuffer());
    } finally {
      clearTimeout(timer);
    }
  }
  const getJson = async url => JSON.parse(new TextDecoder().decode(await get(url)));

  /* ---------- ratings ---------- */

  // The frame as it is logged: raw[] are the 38 model scores 0..255 in the order of session.json labels
  function decode(f, meta) {
    const L = meta.labels, lab = c => (c >= 0 ? L[c] : null);
    const raw = L.map((_, k) => parseInt(f.raw.substr(k * 2, 2), 16));
    const top = raw.map((v, k) => [L[k], v]).sort((a, b) => b[1] - a[1]).slice(0, 5);
    const ema = {}, rounded = {};
    for (const [k, v, p] of f.ema) {
      ema[L[k]] = v / 100;
      rounded[L[k]] = p;
    }
    return {
      seq: f.sq, gen: f.gen, t_ms: f.t, mode: f.mi, event: f.ev, event_class: lab(f.c), held_ms: f.held, miss: f.miss,
      latched: lab(f.lat), mode_top: [[lab(f.c1), f.p1], [lab(f.c2), f.p2]], ema_top_pct: [f.e1, f.e2],
      mode_mass_pct: f.mass / 100, ema_pct: ema, ema_rounded_pct: rounded,
      raw_top5_pct: top.map(([l, v]) => [l, pct(v, meta.raw_scale)]),
      capture_ms: f.cap, infer_ms: f.inf, jpeg_bytes: f.jl, raw,
    };
  }
  const pct = (v, scale) => Math.round(v * scale * 1000) / 10;
  const seen = f => (f.mode_top[0][1] > 0 ? f.mode_top[0][0] : NONE);
  const maxBy = (list, score) => list.reduce((a, b) => (score(b) >= score(a) ? b : a));

  function mostSeen(frames) {
    const n = {};
    for (const f of frames) if (seen(f) !== NONE) n[seen(f)] = (n[seen(f)] || 0) + 1;
    return Object.keys(n).sort((a, b) => n[b] - n[a])[0] || NONE;
  }

  // The board copies both images for this sequence under the ring mutex.
  async function images(boot, f, roles) {
    try {
      const b = await get('/eval_img?sq=' + f.seq + '&boot=' + boot);
      if (b.length !== GRAY + f.jpeg_bytes) return {issue: 'ảnh khung ' + f.seq + ' sai kích thước'};
      return {role: roles[0], roles, seq: f.seq, png: png(b.subarray(0, GRAY)), jpg: b.length > GRAY ? b.slice(GRAY) : null};
    } catch (e) {
      if (e.status === 409) throw e;
      const why = e.status === 404 ? ' đã bị ghi đè' : ' không tải được';
      return {issue: 'ảnh khung ' + f.seq + why};
    }
  }

  async function rate(ok) {
    if (busy || run || method === 'auto' || !info || !S) return;
    const at = new Date(), s = S, meta = info, tester = $('ew').value.trim() || DEFAULT_TESTER;   // what the tester is looking at right now
    if (s.boot !== meta.boot) return;
    const targetSeq = s.sq, targetGen = s.gen;
    if (s.st !== 'ready' || !Number.isSafeInteger(targetSeq) || targetSeq <= 0 || !Number.isSafeInteger(targetGen))
      return say('Chưa ghi: khung hình trên màn hình chưa có trong log.');
    let cutoff = 0;
    for (let i = log.length - 1; i >= 0; i--) {
      if (log[i].boot === s.boot) {
        cutoff = log[i].shown.seq;
        break;
      }
    }
    if (targetSeq <= cutoff) return say('Chưa ghi: hãy đợi khung hình mới rồi bấm lại.');
    let expected = $('ex').value;
    if (expected && (!meta.labels.includes(expected) || !canRateLabel(expected, s.mi)))
      return say('Chưa ghi: hãy chọn ký hiệu phù hợp với chế độ hiện tại.');
    if (!ok && !expected) return say('Chưa ghi: hãy chọn ký hiệu đang làm trong ô "Đang thử" rồi bấm Sai.');
    busy = true;
    buttons();
    try {
      // The frames up to the one on screen, since the last rating (the previous sign does not count)
      const reply = await getJson('/eval?n=' + HISTORY + '&upto=' + targetSeq + '&boot=' + s.boot);
      if (reply.boot !== s.boot) return say('Chưa ghi: board vừa khởi động lại. Hãy đợi khung mới.');
      const all = reply.frames;
      const target = all.find(f => f.sq === targetSeq);
      if (!target) return say('Chưa ghi: khung ' + targetSeq + ' đã bị ghi đè. Hãy đợi khung mới.');
      if (target.gen !== targetGen || target.mi !== s.mi)
        return say('Chưa ghi: khung ' + targetSeq + ' khác cấu hình đang hiển thị.');
      const win = all.filter(f => Number.isSafeInteger(f.sq) && f.sq > cutoff && f.sq <= targetSeq &&
                                  f.gen === targetGen && f.mi === s.mi).map(f => decode(f, meta));
      const now = win[win.length - 1];
      const acc = win.filter(f => f.event === 'ACC').pop();
      const accepted = acc ? acc.event_class : null;
      const recognized = accepted || mostSeen(win);

      if (ok && !expected) {
        if (recognized === NONE) return say('Chưa ghi: board chưa thấy ký hiệu nào. Hãy chọn ký hiệu đang làm.');
        expected = recognized;
      }
      if (!ok && expected === NONE && recognized === NONE)
        return say('Chưa ghi: board cũng không thấy ký hiệu nào. Hãy kiểm tra lại ô "Đang thử".');
      if (ok && expected !== recognized && (accepted || (expected !== NONE && seen(now) !== expected)) &&
          !win.some(f => f.event === 'ACC' && f.event_class === expected))
        return say('Chưa ghi: board nhận ra ' + name(recognized) + '. Hãy kiểm tra lại ô "Đang thử".');

      const expectedIndex = meta.labels.indexOf(expected);
      const best = maxBy(win, f => f.raw[expectedIndex]);
      const wrong = win.filter(f => seen(f) === recognized);
      const want = ok ? [[best, 'best']]
        : [[now, 'click'], [best, 'best'], [wrong.length ? maxBy(wrong, f => f.mode_top[0][1]) : now, 'wrong']];
      const unique = new Map();
      for (const [f, role] of want) {
        if (!unique.has(f.seq)) unique.set(f.seq, {frame: f, roles: []});
        unique.get(f.seq).roles.push(role);
      }
      const imgs = await Promise.all(Array.from(unique.values(), ({frame, roles}) => images(s.boot, frame, roles)));
      const issues = imgs.filter(i => i.issue).map(i => i.issue);
      if (issues.length) return say('Chưa ghi: ' + issues.join(', ') + '. Hãy đợi khung mới rồi bấm lại.');

      log.push({
        method: 'manual', time: stamp(at), tester, ok, expected, recognized, accepted, latched: now.latched,
        shown: {label: s.last || NONE, pct: s.pct, seq: targetSeq}, mode: MODES[s.mi],
        vflip: s.vf, hmirror: s.hm, rotate: s.rot || 0, boot: s.boot, gen: targetGen, first_seq: win[0].seq, frames: win, imgs, meta,
      });
      clearDownload();
      saved = false;
      unsavedCount++;
      show();
    } catch (e) {
      say(e.status === 409 ? 'Chưa ghi: board vừa khởi động lại. Hãy đợi khung mới.'
                          : 'Chưa ghi: mất kết nối với board, bấm lại.');
    } finally {
      busy = false;
      buttons();
    }
  }

  function line(e, i) {
    return '#' + (i + 1) + ' ' + (e.ok ? 'Đúng: ' : 'Sai: ') + name(e.expected) +
           (e.ok ? '' : ' → ' + outcome(e));
  }
  function outcome(e) {
    if (e.recognized !== e.expected) return name(e.recognized);
    return e.accepted === e.expected ? name(e.recognized) : name(e.recognized) + ' (chưa chấp nhận)';
  }
  function modeLabels(m) {
    if (!info || m < 0) return [];
    return info.labels.filter(l => canRateLabel(l, m));
  }
  // Samples per sign of the current method (manual and auto are counted apart)
  function counts() {
    const n = {};
    for (const e of ofMethod(method)) n[e.expected] = (n[e.expected] || 0) + 1;
    return n;
  }
  function updateProgress() {
    const ep = $('ep');
    if (!ep) return;
    const valid = modeLabels(mode >= 0 ? mode : (S ? S.mi : -1));
    if (!valid.length) { ep.textContent = '0/0'; return; }
    const n = counts(), cur = $('ex').value;
    const done = valid.filter(l => (n[l] || 0) >= perSign).length;
    ep.textContent = (cur ? name(cur) + ' ' + (n[cur] || 0) + '/' + perSign + ' · ' : '') + done + '/' + valid.length;
  }
  function nextLabel() {
    if (busy || run || !info) return;
    const m = mode >= 0 ? mode : (S ? S.mi : 1);
    const valid = modeLabels(m);
    if (!valid.length) return;
    const ex = $('ex'), n = counts(), full = l => (n[l] || 0) >= perSign;
    const cur = valid.indexOf(ex.value);
    let pick = null;
    for (let step = 1; step <= valid.length; step++) {
      const cand = valid[(cur + step) % valid.length];
      if (!full(cand)) { pick = cand; break; }
    }
    const left = valid.filter(l => !full(l)).length;
    if (pick) {
      ex.value = pick;
      say('Đang thử tiếp: ' + name(pick) + ' (' + (n[pick] || 0) + '/' + perSign + ' mẫu; còn ' + left + '/' +
          valid.length + ' ký hiệu chưa đủ mẫu).');
    } else {
      pick = valid[(cur + 1) % valid.length];
      ex.value = pick;
      say('Đã đủ ' + perSign + ' mẫu cho cả ' + valid.length + ' ký hiệu trong chế độ này. Chuyển sang ' + name(pick) + '.');
    }
    updateProgress();
  }
  function runLines() {
    const byRun = new Map();
    for (const e of ofMethod('auto')) {
      if (!byRun.has(e.run)) byRun.set(e.run, []);
      byRun.get(e.run).push(e);
    }
    return Array.from(byRun.values(), list => {
      const good = list.filter(e => e.ok).length, wrong = {};
      for (const e of list) if (!e.ok) wrong[e.recognized] = (wrong[e.recognized] || 0) + 1;
      const conf = Object.keys(wrong).sort((a, b) => wrong[b] - wrong[a]).map(k => name(k) + ' ×' + wrong[k]).join(', ');
      return 'Lượt ' + list[0].run + ' · ' + name(list[0].expected) + ': đúng ' + good + '/' + list.length +
             ' (' + (good * 100 / list.length).toFixed(1) + '%)' + (conf ? ' · nhầm thành ' + conf : '');
    });
  }
  function show() {
    const mine = ofMethod(method), right = mine.filter(e => e.ok).length;
    $('nd').textContent = right;
    $('ns').textContent = mine.length - right;
    updateProgress();
    const lines = (method === 'auto' ? runLines() : mine.map(line)).slice(-5).reverse();
    if (method === 'manual' && mine.length) {
      const last = mine[mine.length - 1].expected, n = counts()[last] || 0;
      if (n === perSign) lines.unshift('Đã đủ ' + perSign + ' mẫu cho ' + name(last) + '. Bấm Tiếp để sang ký hiệu khác.');
    }
    if (!saved && unsavedCount >= 20 && unsavedCount % 20 === 0)
      lines.unshift('⚠ Đã có ' + unsavedCount + ' lần chưa xuất ZIP — nên bấm Xuất ZIP để lưu.');
    say(lines.join('\n') || (method === 'auto'
      ? 'Chọn ký hiệu, số mẫu và khoảng cách giữa hai lần ghi rồi bấm Bắt đầu. Có ' + PREP_S + ' giây để chuẩn bị tay.'
      : 'Chưa có đánh giá nào.'));
  }
  function buttons() {
    const idle = !busy && !run;
    $('ed').disabled = $('es').disabled = !idle || method === 'auto' || !info || !S || !S.sq || S.st !== 'ready' ||
                                          S.boot !== info.boot;
    $('eu').disabled = $('ez').disabled = !idle || !log.length;
    if ($('en')) $('en').disabled = !idle || !info;
    const go = el('eGo');
    if (go) go.disabled = !run && (busy || !info || !S || !S.sq || S.st !== 'ready' || S.boot !== info.boot);
    for (const id of ['ex', 'eN', 'eDly', 'emM', 'emA']) if (el(id)) el(id).disabled = !!run;
  }
  // In auto mode the last entry is a whole run: undo removes every sample of it.
  function undo() {
    if (busy || run || !log.length) return;
    const last = log[log.length - 1];
    let removed = 0;
    if (isAuto(last)) {
      while (log.length && isAuto(log[log.length - 1]) && log[log.length - 1].run === last.run) { log.pop(); removed++; }
    } else {
      log.pop();
      removed = 1;
    }
    clearDownload();
    saved = !log.length;
    unsavedCount = Math.max(0, unsavedCount - removed);
    show();
    if (isAuto(last)) say('Đã bỏ lượt ' + last.run + ' (' + removed + ' mẫu của ' + name(last.expected) + ').\n' + $('em').textContent);
    buttons();
  }

  /* ---------- auto mode ---------- */

  function beep(freq, ms) {
    try {
      const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
      if (!AC) return;
      actx = actx || new AC();
      if (actx.state === 'suspended') actx.resume();
      const o = actx.createOscillator(), g = actx.createGain();
      o.frequency.value = freq;
      g.gain.value = 0.08;
      o.connect(g);
      g.connect(actx.destination);
      o.start();
      o.stop(actx.currentTime + ms / 1000);
    } catch (e) { /* sound is only a cue */ }
  }
  function countdown(text, go) {
    const cd = el('eCd');
    if (!cd) return;
    cd.hidden = text === null;
    cd.textContent = text === null ? '' : text;
    if (cd.classList) cd.classList.toggle('go', !!go);
  }
  function loadSettings() {
    try {
      const o = JSON.parse(localStorage.getItem(AUTO_KEY) || '{}');
      if (o.method === 'auto' || o.method === 'manual') method = o.method;
      perSign = clampInt(o.perSign, 1, MAX_SAMPLES, DEFAULT_SAMPLES);
      gapMs = clampInt(o.gapMs, MIN_GAP, MAX_GAP, DEFAULT_GAP);
    } catch (e) { /* storage can be blocked */ }
    if (el('eN')) el('eN').value = perSign;
    if (el('eDly')) el('eDly').value = gapMs;
  }
  function saveSettings() {
    try {
      localStorage.setItem(AUTO_KEY, JSON.stringify({method, perSign, gapMs}));
    } catch (e) { /* the values still apply to this page */ }
  }
  function readInputs() {
    if (el('eN')) el('eN').value = perSign = clampInt(el('eN').value, 1, MAX_SAMPLES, perSign);
    if (el('eDly')) el('eDly').value = gapMs = clampInt(el('eDly').value, MIN_GAP, MAX_GAP, gapMs);
    saveSettings();
    updateProgress();
  }
  function setMethod(m) {
    if (run || (m !== 'auto' && m !== 'manual')) return;
    method = m;
    saveSettings();
    const auto = m === 'auto';
    for (const [id, on] of [['emM', !auto], ['emA', auto]]) {
      const b = el(id);
      if (b && b.classList) b.classList.toggle('on', on);
      if (b && b.setAttribute) b.setAttribute('aria-pressed', on);
    }
    for (const id of ['ed', 'es']) if ($(id)) $(id).hidden = auto;
    if (el('eGo')) el('eGo').hidden = !auto;
    if (el('eDlyBox')) el('eDlyBox').hidden = !auto;
    countdown(null);
    show();
    buttons();
  }
  function setGoLabel(running) {
    const go = el('eGo');
    if (!go) return;
    const key = running ? 'autoStop' : 'autoStart';
    if (go.dataset) go.dataset.t = key;   // the page's language switch keeps the right label
    go.textContent = tr(key, running ? 'Dừng' : 'Bắt đầu');
    if (go.classList) go.classList.toggle('text-err', running);
  }

  // Takes the newest frame if it is newer than the last sample. Returns {entry}, {retry} or {fatal}.
  async function takeSample(r) {
    const s = S;
    if (!s || s.boot !== r.boot) return {fatal: 'board vừa khởi động lại'};
    if (s.mi !== r.mi) return {fatal: 'chế độ gõ đã đổi giữa chừng'};
    let reply;
    try {
      reply = await getJson('/eval?n=1&boot=' + r.boot);
    } catch (e) {
      if (e.status === 409) return {fatal: 'board vừa khởi động lại'};
      return {retry: 'mất kết nối'};
    }
    if (reply.boot !== r.boot) return {fatal: 'board vừa khởi động lại'};
    const f = reply.frames && reply.frames[reply.frames.length - 1];
    if (!f || !Number.isSafeInteger(f.sq) || f.sq <= r.lastSeq) return {retry: 'chưa có khung mới'};
    if (f.mi !== r.mi) return {fatal: 'chế độ gõ đã đổi giữa chừng'};
    if (f.gen !== r.gen) return {fatal: 'hướng camera đã đổi giữa chừng'};
    const d = decode(f, r.meta);
    let img;
    try {
      img = await images(r.boot, d, ['sample']);
    } catch (e) {
      return {fatal: 'board vừa khởi động lại'};
    }
    if (img.issue) return {retry: img.issue};
    const predicted = seen(d), [rawTop1, rawPct] = d.raw_top5_pct[0];
    return {entry: {
      method: 'auto', run: r.id, sample: r.done + 1, time: stamp(new Date()), tester: r.tester, ok: predicted === r.label,
      expected: r.label, recognized: predicted, predicted_pct: d.mode_top[0][1] > 0 ? d.mode_top[0][1] : 0,
      raw_top1: rawTop1, raw_top1_pct: rawPct, raw_ok: rawTop1 === r.label, accepted: null, latched: d.latched,
      filter_event: d.event || null, filter_class: d.event_class, gap_ms: r.gap, prep_s: PREP_S,
      shown: {label: s.last || NONE, pct: s.pct, seq: f.sq}, mode: MODES[r.mi],
      vflip: s.vf, hmirror: s.hm, rotate: s.rot || 0, boot: r.boot, gen: r.gen, first_seq: f.sq,
      frames: [d], imgs: [img], meta: r.meta,
    }};
  }

  async function startAuto() {
    if (run) { run.stop = true; return; }
    if (busy || method !== 'auto' || !info || !S) return;
    readInputs();
    const s = S, meta = info, label = $('ex').value;
    if (s.boot !== meta.boot || s.st !== 'ready' || !Number.isSafeInteger(s.sq) || !Number.isSafeInteger(s.gen))
      return say('Chưa chạy: board chưa sẵn sàng.');
    if (!label) return say('Chưa chạy: hãy chọn ký hiệu cần thử trong ô bên trái (hoặc bấm Tiếp).');
    if (!meta.labels.includes(label) || !canRateLabel(label, s.mi))
      return say('Chưa chạy: hãy chọn ký hiệu phù hợp với chế độ hiện tại.');
    const r = run = {
      id: ++runs, label, n: perSign, gap: gapMs, done: 0, ok: 0, stop: false, boot: s.boot, gen: s.gen, mi: s.mi,
      meta, lastSeq: s.sq, tester: $('ew').value.trim() || DEFAULT_TESTER,
    };
    setGoLabel(true);
    buttons();
    let why = null;
    try {
      for (let left = PREP_S; left > 0 && !r.stop; left--) {
        countdown(String(left));
        say('Lượt ' + r.id + ' · ' + name(label) + ': chuẩn bị tay, bắt đầu ghi sau ' + left + ' giây.');
        beep(660, 90);
        for (let k = 0; k < 10 && !r.stop; k++) await sleep(100);
      }
      if (!r.stop) beep(990, 250);
      // Only frames inferred after the countdown count
      if (S && S.boot === r.boot && Number.isSafeInteger(S.sq)) r.lastSeq = Math.max(r.lastSeq, S.sq);
      let misses = 0;
      while (!r.stop && r.done < r.n) {
        if (el('rateBody') && el('rateBody').hidden) { why = 'đã đóng phần test'; break; }
        if (el('testWrap') && el('testWrap').hidden) { why = 'đã đóng phần test'; break; }
        const t0 = Date.now(), got = await takeSample(r);
        if (got.fatal) { why = got.fatal; break; }
        if (got.retry) {
          if (++misses > MAX_RETRY) { why = got.retry; break; }
          await sleep(80);
          continue;
        }
        misses = 0;
        const e = got.entry;
        log.push(e);
        r.lastSeq = e.first_seq;
        r.done++;
        if (e.ok) r.ok++;
        saved = false;
        unsavedCount++;
        clearDownload();
        countdown(r.done + '/' + r.n, true);
        $('nd').textContent = ofMethod('auto').filter(x => x.ok).length;
        $('ns').textContent = ofMethod('auto').filter(x => !x.ok).length;
        updateProgress();
        say('Lượt ' + r.id + ' · ' + name(label) + ': mẫu ' + r.done + '/' + r.n + ' → ' + name(e.recognized) + ' ' +
            e.predicted_pct + '% ' + (e.ok ? '✓' : '✗') + ' · đúng ' + r.ok + '/' + r.done);
        if (r.done < r.n && !r.stop) await sleep(Math.max(0, r.gap - (Date.now() - t0)));
      }
    } finally {
      run = null;
      setGoLabel(false);
      countdown(null);
      beep(r.done >= r.n ? 880 : 330, 300);
      const head = 'Lượt ' + r.id + ' · ' + name(label) + ': ' +
        (r.done >= r.n ? 'xong' : (why ? 'dừng vì ' + why : 'đã dừng') + ' sau ' + r.done + '/' + r.n + ' mẫu') +
        (r.done ? ', đúng ' + r.ok + '/' + r.done + ' (' + (r.ok * 100 / r.done).toFixed(1) + '%).' : '.');
      show();
      if (r.done >= r.n) nextLabel();
      const next = r.done >= r.n ? '\nKế tiếp: ' + name($('ex').value) + '. Bấm Bắt đầu khi sẵn sàng.' : '';
      const unsaved = unsavedCount >= 100 ? '\n⚠ Có ' + unsavedCount + ' mẫu chưa xuất ZIP — nên bấm Tải file ZIP.' : '';
      say(head + next + unsaved + '\n\n' + runLines().slice(-5).reverse().join('\n'));
      buttons();
    }
  }

  /* ---------- report ---------- */

  const pad = (n, w) => String(n).padStart(w || 2, '0');
  const cell = (s, w) => String(s).padEnd(w);
  function stamp(d) {
    const z = -d.getTimezoneOffset(), a = Math.abs(z);
    return d.getFullYear() + '-' + pad(d.getMonth() + 1) + '-' + pad(d.getDate()) + 'T' + pad(d.getHours()) + ':' +
           pad(d.getMinutes()) + ':' + pad(d.getSeconds()) + (z < 0 ? '-' : '+') + pad(a / 60 | 0) + ':' + pad(a % 60);
  }

  // Explain the recorded filter decision for a rating marked Sai.
  function diagnose(e) {
    const {filter: F, labels, raw_scale} = e.meta, win = e.frames;
    const target = win.filter(f => f.event_class === e.expected);
    const decision = target.filter(f => f.event === 'HOLD' || f.event === 'REL').pop();
    const ema = Math.max(...win.map(f => f.ema_rounded_pct[e.expected] || 0));
    const need = COMMANDS.includes(e.expected) ? F.cmd_enter_pct : F.enter_pct;
    const mean = labels.map((l, k) => [l, win.reduce((a, f) => a + f.raw[k], 0) / win.length])
      .sort((a, b) => b[1] - a[1]).slice(0, 3).map(([l, v]) => l + ' ' + pct(v, raw_scale) + '%').join(', ');
    let why;
    if (e.accepted && e.accepted !== e.expected) why = 'chấp nhận nhầm thành ' + e.accepted;
    else if (e.accepted) why = 'board đã chấp nhận đúng ký hiệu nhưng người thử chấm Sai';
    else if (e.expected === NONE) why = 'không có tay nhưng board thấy ' + e.recognized;
    else if (decision && decision.event === 'REL') why = 'đã ngừng giữ trước khi chấp nhận (REL)';
    else if (decision || target.length) why = 'đã bắt đầu giữ, chưa có chấp nhận';
    else if (ema < need) why = 'không đủ ngưỡng';
    else why = 'đạt ngưỡng EMA, chưa có sự kiện bắt đầu giữ';
    return why + ' | EMA ' + e.expected + ' cao nhất ' + ema + '% (cần ' + need + '%) | raw trung bình: ' + mean;
  }

  // Per-sign scores of the auto samples: top-1 after the mode filter (the verdict) and raw top-1
  function autoStats(entries, labels) {
    const rows = new Map(), conf = {}, cols = new Set();
    for (const e of entries) {
      if (!rows.has(e.expected)) rows.set(e.expected, {l: e.expected, n: 0, ok: 0, rawOk: 0, pct: 0, wrong: {}});
      const r = rows.get(e.expected);
      r.n++;
      r.pct += e.predicted_pct;
      if (e.ok) r.ok++;
      if (e.raw_ok) r.rawOk++;
      if (!e.ok) r.wrong[e.recognized] = (r.wrong[e.recognized] || 0) + 1;
      conf[e.expected] = conf[e.expected] || {};
      conf[e.expected][e.recognized] = (conf[e.expected][e.recognized] || 0) + 1;
      cols.add(e.recognized);
    }
    const order = l => (labels.includes(l) ? labels.indexOf(l) : labels.length);
    const list = Array.from(rows.values()).sort((a, b) => order(a.l) - order(b.l)).map(r => ({
      ...r, meanPct: r.pct / r.n,
      conf: Object.keys(r.wrong).sort((a, b) => r.wrong[b] - r.wrong[a]).map(k => k + ' ×' + r.wrong[k]).join(', '),
    }));
    const total = entries.length, ok = entries.filter(e => e.ok).length, rawOk = entries.filter(e => e.raw_ok).length;
    const signs = list.map(r => r.l);
    return {
      total, ok, rawOk, rows: list, conf, signs,
      cols: [...signs, ...[...cols].filter(c => !signs.includes(c)).sort((a, b) => order(a) - order(b))],
      meanPct: total ? entries.reduce((a, e) => a + e.predicted_pct, 0) / total : 0,
      macro: list.length ? list.reduce((a, r) => a + r.ok / r.n, 0) / list.length : 0,
    };
  }
  const pctOf = (a, b) => (b ? (a * 100 / b).toFixed(1) + '%' : '-');
  const csvCell = v => (/[",\r\n]/.test(String(v)) ? '"' + String(v).replace(/"/g, '""') + '"' : String(v));
  const csv = rows => '\ufeff' + rows.map(r => r.map(csvCell).join(',')).join('\r\n') + '\r\n';

  function report(tester, when, boots) {
    const L = [...new Set(Object.values(boots).flatMap(meta => meta.labels))];
    const manual = ofMethod('manual'), auto = ofMethod('auto');
    const out = [], put = s => out.push(s === undefined ? '' : s);
    const right = manual.filter(e => e.ok).length;
    put('BÁO CÁO ĐÁNH GIÁ NHẬN DIỆN KÝ HIỆU TAY');
    put('Người thử: ' + tester + ' | Xuất lúc: ' + when);
    for (const meta of Object.values(boots)) {
      const F = meta.filter;
      put('Boot ' + meta.boot + ' | Firmware: ' + meta.fw + ' (' + meta.built + ') | Model: ' + meta.model_bytes + ' byte, CRC32 ' + meta.model_crc32);
      put('Ngưỡng: vào ' + F.enter_pct + '%, giữ ' + F.stay_pct + '%, cách hạng 2 ' + F.margin_pct + '%, giữ ' + F.hold_ms +
          ' ms; ký hiệu lệnh: vào ' + F.cmd_enter_pct + '%, giữ ' + F.cmd_hold_ms + ' ms; EMA alpha ' + F.alpha_pct / 100);
    }
    if (manual.length) {
      put();
      put('=== CHẤM THỦ CÔNG (người thử bấm Đúng / Sai) ===');
      put('TỔNG: ' + manual.length + ' lần, Đúng ' + right + ', Sai ' + (manual.length - right) + ', tỉ lệ đúng ' + pctOf(right, manual.length));
      put();
      put('THEO KÝ HIỆU');
      put(cell('Ký hiệu', 14) + cell('Đúng', 6) + cell('Sai', 6) + cell('Tỉ lệ', 8) + 'Nhầm thành');
      for (const l of L) {
        const es = manual.filter(e => e.expected === l);
        if (!es.length) continue;
        const good = es.filter(e => e.ok).length, n = {};
        for (const e of es) if (!e.ok) {
          const k = e.recognized === l && e.accepted !== l ? l + ' chưa chấp nhận' : e.recognized;
          n[k] = (n[k] || 0) + 1;
        }
        put(cell(l, 14) + cell(good, 6) + cell(es.length - good, 6) + cell(pctOf(good, es.length), 8) +
            Object.keys(n).sort((a, b) => n[b] - n[a]).map(k => k + ' x' + n[k]).join(', '));
      }
      const left = L.filter(l => !manual.some(e => e.expected === l));
      put();
      put('CHƯA THỬ: ' + (left.join(' ') || 'không còn'));
      put();
      put('CÁC LẦN SAI');
      manual.forEach((e, i) => {
        if (!e.ok) put('#' + pad(i + 1, 3) + ' ' + e.mode + ' | ' + e.expected + ' -> ' + e.recognized + ' | ' + diagnose(e));
      });
      if (right === manual.length) put('không có');
    }
    if (auto.length) {
      const A = autoStats(auto, L), gaps = [...new Set(auto.map(e => e.gap_ms))].join(', ');
      put();
      put('=== CHẤM TỰ ĐỘNG (top-1 từng khung so với ký hiệu cần thử) ===');
      put('Chuẩn bị ' + PREP_S + ' s, khoảng cách giữa hai mẫu: ' + gaps + ' ms, số lượt: ' + new Set(auto.map(e => e.run)).size);
      put('TỔNG: ' + A.total + ' mẫu, Đúng ' + A.ok + ', Sai ' + (A.total - A.ok) + ', độ chính xác top-1 ' + pctOf(A.ok, A.total) +
          ' (trung bình theo ký hiệu ' + (A.macro * 100).toFixed(1) + '%)');
      put('Top-1 của model gốc (trước lọc chế độ): ' + pctOf(A.rawOk, A.total) + ' | độ tin cậy top-1 trung bình ' + A.meanPct.toFixed(1) + '%');
      put();
      put(cell('Ký hiệu', 14) + cell('Mẫu', 6) + cell('Đúng', 6) + cell('Tỉ lệ', 8) + cell('Gốc', 8) + cell('Tin cậy', 9) + 'Nhầm thành');
      for (const r of A.rows)
        put(cell(r.l, 14) + cell(r.n, 6) + cell(r.ok, 6) + cell(pctOf(r.ok, r.n), 8) + cell(pctOf(r.rawOk, r.n), 8) +
            cell(r.meanPct.toFixed(1) + '%', 9) + (r.conf || '-'));
      put();
      put('Ma trận nhầm lẫn: auto_confusion.csv (hàng = ký hiệu cần thử, cột = top-1). Từng mẫu: auto_samples.csv.');
    }
    put();
    put('CÁCH ĐỌC');
    put('events.jsonl: mỗi dòng một lần đánh giá, method = manual (người chấm) hoặc auto (tự động).');
    put('  expected = ký hiệu người thử làm, recognized = board hiểu là gì,');
    put('  manual: accepted = ký hiệu được chấp nhận trong lần này, latched = ký hiệu còn giữ lúc bấm, shown = nhãn trên màn hình.');
    put('  manual: frames = tới ' + HISTORY + ' khung mới kể từ lần chấm trước trong cùng boot và cấu hình đầu vào (gen).');
    put('  auto: một khung mỗi mẫu; recognized = top-1 sau lọc chế độ (chưa qua bộ lọc giữ), raw_top1 = top-1 của model gốc.');
    put('  raw = 38 điểm gốc của model trước khi lọc theo chế độ (x raw_scale, thứ tự labels theo boot trong session.json).');
    put('  mode_top = hạng 1, 2 sau lọc chế độ. ema_rounded_pct = điểm EMA nguyên mà bộ lọc dùng (từ 0.5% trở lên).');
    put('images/*.png: đúng ảnh xám 96x96 đã đưa vào model. images/*.jpg: ảnh camera của cùng khung hình.');
    put('  best = khung model cho ký hiệu đúng điểm cao nhất, click = lúc bấm, wrong = khung thấy nhầm rõ nhất.');
    put('  Tay có thể đã rời đi ở ảnh click: khi phân tích, ưu tiên best và wrong.');
    put('images/auto/<ký hiệu>/: ảnh của từng mẫu tự động, tên tệp có số lượt, số mẫu, dung/sai và top-1.');
    return out.join('\r\n') + '\r\n';
  }

  /* ---------- PNG and ZIP (stored, no compression) ---------- */

  const CRC = Uint32Array.from({length: 256}, (_, v) => {
    for (let b = 0; b < 8; b++) v = (v >>> 1) ^ (v & 1 ? 0xedb88320 : 0);
    return v;
  });
  function crc32(bytes) {
    let c = 0xffffffff;
    for (let i = 0; i < bytes.length; i++) c = (c >>> 8) ^ CRC[(c ^ bytes[i]) & 255];
    return (c ^ 0xffffffff) >>> 0;
  }

  // 8-bit grayscale PNG, pixel for pixel the model input
  function png(gray) {
    const parts = [Uint8Array.of(0x89, 0x50, 0x4e, 0x47, 13, 10, 26, 10)];
    const chunk = (type, data) => {
      const b = new Uint8Array(12 + data.length), v = new DataView(b.buffer);
      v.setUint32(0, data.length);
      for (let i = 0; i < 4; i++) b[4 + i] = type.charCodeAt(i);
      b.set(data, 8);
      v.setUint32(8 + data.length, crc32(b.subarray(4, 8 + data.length)));
      parts.push(b);
    };
    const head = new Uint8Array(13), hv = new DataView(head.buffer);
    hv.setUint32(0, IMG);
    hv.setUint32(4, IMG);
    head[8] = 8;   // bits per pixel, grayscale

    const n = IMG * (IMG + 1), z = new Uint8Array(n + 11), zv = new DataView(z.buffer);
    z.set([0x78, 0x01, 0x01]);   // zlib header, one stored block
    zv.setUint16(3, n, true);
    zv.setUint16(5, ~n & 0xffff, true);
    for (let y = 0; y < IMG; y++) z.set(gray.subarray(y * IMG, (y + 1) * IMG), 7 + y * (IMG + 1) + 1);
    let a = 1, b = 0;
    for (let i = 7; i < 7 + n; i++) { a = (a + z[i]) % 65521; b = (b + a) % 65521; }
    zv.setUint32(7 + n, b * 65536 + a);

    chunk('IHDR', head);
    chunk('IDAT', z);
    chunk('IEND', new Uint8Array(0));
    return join(parts);
  }
  function join(parts) {
    const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
    let o = 0;
    for (const p of parts) { out.set(p, o); o += p.length; }
    return out;
  }

  function zip(files, when) {
    if (files.length > ZIP_MAX_ENTRIES)
      throw new Error('ZIP chỉ chứa tối đa ' + ZIP_MAX_ENTRIES + ' mục.');
    const body = [], dir = [], enc = new TextEncoder();
    let archiveSize = 22;
    const entries = files.map(([path, data]) => {
      const bytes = enc.encode(path);
      if (bytes.length > 0xffff) throw new Error('Tên tệp trong ZIP quá dài.');
      if (data.length > ZIP_MAX_BYTES) throw new Error('Một tệp vượt giới hạn 4 GiB của ZIP.');
      archiveSize += 76 + 2 * bytes.length + data.length;
      if (archiveSize > ZIP_MAX_BYTES) throw new Error('Phiên đánh giá vượt giới hạn 4 GiB của ZIP.');
      return [bytes, data];
    });
    const time = when.getHours() << 11 | when.getMinutes() << 5 | when.getSeconds() >> 1;
    const date = when.getFullYear() - 1980 << 9 | when.getMonth() + 1 << 5 | when.getDate();
    let off = 0, dirSize = 0;
    for (const [p, data] of entries) {
      const h = new DataView(new ArrayBuffer(46));
      h.setUint32(0, 0x02014b50, true);
      h.setUint16(4, 20, true);
      h.setUint16(6, 20, true);
      h.setUint16(8, 0x0800, true);   // EFS: filenames are UTF-8
      h.setUint16(12, time, true);
      h.setUint16(14, date, true);
      h.setUint32(16, crc32(data), true);
      h.setUint32(20, data.length, true);
      h.setUint32(24, data.length, true);
      h.setUint16(28, p.length, true);
      h.setUint32(42, off, true);
      const l = new Uint8Array(30);   // the local header repeats bytes 6..31 of the central one
      l.set([0x50, 0x4b, 3, 4]);
      l.set(new Uint8Array(h.buffer, 6, 26), 4);
      body.push(l, p, data);
      dir.push(new Uint8Array(h.buffer), p);
      off += 30 + p.length + data.length;
      dirSize += 46 + p.length;
    }
    const end = new DataView(new ArrayBuffer(22));
    end.setUint32(0, 0x06054b50, true);
    end.setUint16(8, files.length, true);
    end.setUint16(10, files.length, true);
    end.setUint32(12, dirSize, true);
    end.setUint32(16, off, true);
    return new Blob([...body, ...dir, end.buffer], {type: 'application/zip'});
  }

  function exportZip() {
    if (busy || !log.length) return;
    try {
      downloadZip();
    } catch (e) {
      say('Chưa xuất: ' + e.message + ' Các đánh giá vẫn được giữ.');
    }
  }

  function clearDownload() {
    const a = $('edl');
    if (a.hidden) return;
    URL.revokeObjectURL(a.href);
    a.removeAttribute('href');
    a.hidden = true;
  }

  function meanRawTop1(e) {
    const {labels} = e.meta, win = e.frames;
    let best = labels[0], bestSum = -1;
    for (let k = 0; k < labels.length; k++) {
      let sum = 0;
      for (const f of win) sum += f.raw[k];
      if (sum > bestSum) { bestSum = sum; best = labels[k]; }
    }
    return best;
  }

  function classifyFail(e) {
    if (e.expected === NONE) return {code: 'NONE_FP', tag: 'NHẬN NHẦM NỀN', css: 'b-none'};
    const rawTop1 = meanRawTop1(e);
    if (e.recognized === e.expected && e.accepted !== e.expected)
      return {code: 'GATE', tag: 'KẸT BỘ LỌC', css: 'b-gate'};
    if (rawTop1 === e.expected && e.recognized !== e.expected)
      return {code: 'MODE', tag: 'LỌC CHẾ ĐỘ', css: 'b-mode'};
    if (rawTop1 === e.expected)
      return {code: 'GATE', tag: 'KẸT BỘ LỌC', css: 'b-gate'};
    return {code: 'MODEL', tag: 'MODEL SAI', css: 'b-model'};
  }

  const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));

  function htmlReport(tester, when, boots, records) {
    const L = [...new Set(Object.values(boots).flatMap(meta => meta.labels))];
    const manual = ofMethod('manual'), auto = ofMethod('auto');
    const total = manual.length, right = manual.filter(e => e.ok).length, failCount = total - right;
    const pctStr = (a, b) => (b ? (a * 100 / b).toFixed(1) + '%' : '-');
    const buckets = {MODEL: 0, GATE: 0, MODE: 0, NONE_FP: 0};
    const fails = [];
    records.forEach((rec, i) => {
      const e = log[i];
      if (!isAuto(e) && !e.ok) {
        const cls = classifyFail(e);
        buckets[cls.code]++;
        fails.push({id: i + 1, e, rec, cls});
      }
    });
    let advice = 'Tất cả lần thử đều đạt!';
    if (failCount > 0) {
      const topBucket = Object.entries(buckets).sort((a, b) => b[1] - a[1])[0][0];
      if (topBucket === 'MODEL') advice = 'Đa số lỗi là MODEL SAI (nhầm ngay từ điểm raw) → ưu tiên lọc ảnh sai sang bo_sung_*.zip để train bù.';
      else if (topBucket === 'GATE') advice = 'Đa số lỗi là KẸT BỘ LỌC (raw đã đúng nhưng không qua ngưỡng 55%/12%/800ms) → kiểm tra tư thế giữ ổn định hoặc nới nhẹ ngưỡng sign_filter.';
      else if (topBucket === 'MODE') advice = 'Đa số lỗi do LỌC CHẾ ĐỘ (raw đúng nhưng bị gộp/loại theo chế độ) → kiểm tra chế độ đang bật và cặp D/1, W/6, O/0, F/9, 2/V/U/R/K.';
      else advice = 'Đa số lỗi là NHẬN NHẦM NỀN (không có tay nhưng model vẫn đoán) → kiểm tra nền sau khung vàng và tăng mẫu NONE.';
    }
    const perLabel = [];
    for (const l of L) {
      const es = manual.filter(e => e.expected === l);
      if (!es.length) continue;
      const good = es.filter(e => e.ok).length, conf = {};
      for (const e of es) if (!e.ok) {
        const k = e.recognized === l && e.accepted !== l ? l + ' (chưa chấp nhận)' : e.recognized;
        conf[k] = (conf[k] || 0) + 1;
      }
      perLabel.push({
        l, good, bad: es.length - good, rate: good / es.length,
        conf: Object.keys(conf).sort((a, b) => conf[b] - conf[a]).map(k => k + ' ×' + conf[k]).join(', '),
      });
    }
    perLabel.sort((a, b) => a.rate - b.rate || b.bad - a.bad);
    const rows = perLabel.map(r =>
      '<tr><td><b>' + esc(name(r.l)) + '</b></td><td>' + r.good + '</td><td>' + r.bad + '</td><td>' +
      pctStr(r.good, r.good + r.bad) + '</td><td>' + esc(r.conf || '-') + '</td></tr>'
    ).join('');
    const cards = fails.map(({id, e, rec, cls}) => {
      const imgs = rec.images.map(im =>
        '<figure><img class="m" src="' + esc(im.model_png) + '" alt="model 96x96">' +
        (im.camera_jpg ? '<img class="c" src="' + esc(im.camera_jpg) + '" alt="camera">' : '') +
        '<figcaption>' + esc(im.roles.join('+') + ' (sq ' + im.seq + ')') + '</figcaption></figure>'
      ).join('');
      return '<div class="card"><div class="ch"><span class="badge ' + cls.css + '">' + esc(cls.tag) + '</span>' +
        '<b>#' + id + ' ' + esc(name(e.expected)) + ' → ' + esc(outcome(e)) + '</b>' +
        '<span class="meta">' + esc(e.mode + ' · ' + e.tester) + '</span></div>' +
        '<div class="diag">' + esc(diagnose(e)) + '</div><div class="figs">' + imgs + '</div></div>';
    }).join('') || '<p class="ok">Không có ca sai nào.</p>';
    const bootLines = Object.values(boots).map(m =>
      'Boot ' + esc(m.boot) + ' | FW ' + esc(m.fw) + ' (' + esc(m.built) + ') | Model ' +
      m.model_bytes + ' B, CRC32 ' + esc(m.model_crc32)
    ).join('<br>');
    return '<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">' +
      '<title>Báo cáo đánh giá — ' + esc(tester) + '</title><style>' +
      'body{font-family:Arial,sans-serif;background:#0f1412;color:#e8efe9;margin:0;padding:18px;line-height:1.4}' +
      'h1,h2{color:#7fd1b0;margin:14px 0 8px}h1{font-size:22px;margin-top:0}h2{font-size:17px}' +
      '.kpis{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0}.kpi{background:#1a2320;padding:10px 14px;border-radius:8px;min-width:110px}' +
      '.kpi b{font-size:20px;display:block}.tip{background:#1d2b24;border-left:4px solid #ffd166;padding:10px 12px;border-radius:6px;margin:10px 0}' +
      'table{border-collapse:collapse;width:100%;max-width:860px;background:#1a2320;border-radius:8px;overflow:hidden}' +
      'th,td{padding:7px 10px;border-bottom:1px solid #26352f;text-align:left;font-size:14px}th{background:#24312c}' +
      '.card{background:#1a2320;border-radius:10px;padding:12px;margin:12px 0}.ch{display:flex;flex-wrap:wrap;gap:8px;align-items:center}' +
      '.meta{color:#9fb3a8;font-size:13px;margin-left:auto}.diag{color:#cbd8d1;font-size:13px;margin:6px 0 8px}' +
      '.badge{font-size:12px;font-weight:bold;padding:3px 8px;border-radius:6px;color:#0f1412}' +
      '.b-model{background:#ff7b72}.b-gate{background:#ffd166}.b-mode{background:#79c0ff}.b-none{background:#d2a8ff}' +
      '.figs{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0;background:#121916;padding:8px;border-radius:8px;text-align:center}' +
      'img.m{width:96px;height:96px;image-rendering:pixelated;border-radius:4px;vertical-align:top;margin-right:6px}' +
      'img.c{height:96px;border-radius:4px;vertical-align:top}figcaption{font-size:12px;color:#9fb3a8;margin-top:4px}' +
      '.sub{color:#9fb3a8;font-size:13px}.ok{color:#7fd1b0}' +
      'table.cm{width:auto;max-width:none}table.cm th,table.cm td{padding:4px 6px;text-align:center;font-size:12px;min-width:22px}' +
      'td.hit{background:#1f5c3f;color:#e8efe9;font-weight:bold}td.miss{background:#5c2626;color:#ffd7d3}td.zero{color:#3d4c45}' +
      '.scroll{overflow-x:auto;max-width:100%}.figs.small figure{padding:5px}.figs.small img.m,.figs.small img.c{height:72px}' +
      '.figs.small img.m{width:72px}</style></head><body>' +
      '<h1>Báo cáo đánh giá nhận diện ký hiệu tay</h1>' +
      '<div class="sub">Người thử: <b>' + esc(tester) + '</b> · Xuất lúc: ' + esc(when) + '<br>' + bootLines + '</div>' +
      (manual.length ? '<h2>Chấm thủ công</h2><div class="kpis">' +
      '<div class="kpi"><span>Tổng thử</span><b>' + total + '</b></div>' +
      '<div class="kpi"><span>Đúng</span><b class="ok">' + right + '</b></div>' +
      '<div class="kpi"><span>Sai</span><b style="color:#ff7b72">' + failCount + '</b></div>' +
      '<div class="kpi"><span>Tỉ lệ đúng</span><b>' + pctStr(right, total) + '</b></div>' +
      '<div class="kpi"><span>Model sai</span><b>' + buckets.MODEL + '</b></div>' +
      '<div class="kpi"><span>Kẹt bộ lọc</span><b>' + buckets.GATE + '</b></div>' +
      '<div class="kpi"><span>Lọc chế độ</span><b>' + buckets.MODE + '</b></div>' +
      '<div class="kpi"><span>Nhầm nền</span><b>' + buckets.NONE_FP + '</b></div></div>' +
      '<div class="tip">' + esc(advice) + '</div>' +
      '<h2>Theo ký hiệu (yếu nhất lên đầu)</h2>' +
      '<table><thead><tr><th>Ký hiệu</th><th>Đúng</th><th>Sai</th><th>Tỉ lệ</th><th>Nhầm thành</th></tr></thead><tbody>' + rows + '</tbody></table>' +
      '<h2>Chi tiết các lần Sai (' + failCount + ')</h2>' + cards : '') +
      autoHtml(auto, records, L) + '</body></html>\n';
  }

  const MAX_FAIL_FIGS = 150;
  function autoHtml(auto, records, L) {
    if (!auto.length) return '';
    const A = autoStats(auto, L), byEntry = new Map(log.map((e, i) => [e, records[i]]));
    const gaps = [...new Set(auto.map(e => e.gap_ms))].join(', ');
    const rows = A.rows.map(r =>
      '<tr><td><b>' + esc(name(r.l)) + '</b></td><td>' + r.n + '</td><td>' + r.ok + '</td><td>' + (r.n - r.ok) +
      '</td><td><b>' + pctOf(r.ok, r.n) + '</b></td><td>' + pctOf(r.rawOk, r.n) + '</td><td>' + r.meanPct.toFixed(1) +
      '%</td><td>' + esc(r.conf || '-') + '</td></tr>').join('');
    const head = '<tr><th>Cần thử \\ Top-1</th>' + A.cols.map(c => '<th>' + esc(c) + '</th>').join('') + '</tr>';
    const body = A.signs.map(l => '<tr><th>' + esc(l) + '</th>' + A.cols.map(c => {
      const v = (A.conf[l] || {})[c] || 0;
      return '<td class="' + (!v ? 'zero' : c === l ? 'hit' : 'miss') + '">' + v + '</td>';
    }).join('') + '</tr>').join('');
    const wrong = auto.filter(e => !e.ok);
    const figs = wrong.slice(0, MAX_FAIL_FIGS).map(e => {
      const im = byEntry.get(e).images[0];
      return '<figure><img class="m" src="' + esc(im.model_png) + '" alt="model 96x96">' +
        (im.camera_jpg ? '<img class="c" src="' + esc(im.camera_jpg) + '" alt="camera">' : '') +
        '<figcaption>' + esc('L' + e.run + '#' + e.sample + ' ' + e.expected + ' → ' + e.recognized + ' ' + e.predicted_pct + '%') +
        '</figcaption></figure>';
    }).join('');
    return '<h2>Chấm tự động (top-1 từng khung)</h2>' +
      '<div class="sub">Chuẩn bị ' + PREP_S + ' s, khoảng cách giữa hai mẫu ' + esc(gaps) + ' ms, ' +
      new Set(auto.map(e => e.run)).size + ' lượt. Kết quả lấy top-1 sau lọc chế độ của từng khung (chưa qua bộ lọc giữ).</div>' +
      '<div class="kpis">' +
      '<div class="kpi"><span>Tổng mẫu</span><b>' + A.total + '</b></div>' +
      '<div class="kpi"><span>Đúng</span><b class="ok">' + A.ok + '</b></div>' +
      '<div class="kpi"><span>Sai</span><b style="color:#ff7b72">' + (A.total - A.ok) + '</b></div>' +
      '<div class="kpi"><span>Độ chính xác</span><b>' + pctOf(A.ok, A.total) + '</b></div>' +
      '<div class="kpi"><span>TB theo ký hiệu</span><b>' + (A.macro * 100).toFixed(1) + '%</b></div>' +
      '<div class="kpi"><span>Top-1 model gốc</span><b>' + pctOf(A.rawOk, A.total) + '</b></div>' +
      '<div class="kpi"><span>Tin cậy TB</span><b>' + A.meanPct.toFixed(1) + '%</b></div></div>' +
      '<h2>Theo ký hiệu</h2>' +
      '<table><thead><tr><th>Ký hiệu</th><th>Mẫu</th><th>Đúng</th><th>Sai</th><th>Độ chính xác</th><th>Top-1 gốc</th>' +
      '<th>Tin cậy TB</th><th>Nhầm thành</th></tr></thead><tbody>' + rows + '</tbody></table>' +
      '<h2>Ma trận nhầm lẫn</h2><div class="scroll"><table class="cm"><thead>' + head + '</thead><tbody>' + body +
      '</tbody></table></div>' +
      '<h2>Các mẫu sai (' + wrong.length + (wrong.length > MAX_FAIL_FIGS ? ', hiện ' + MAX_FAIL_FIGS + ' mẫu đầu' : '') + ')</h2>' +
      (figs ? '<div class="figs small">' + figs + '</div>' : '<p class="ok">Không có mẫu sai nào.</p>');
  }

  function downloadZip() {
    const count = log.reduce((n, e) => n + e.imgs.reduce((m, p) => m + (p.jpg ? 2 : 1), 0), 6);
    if (count > ZIP_MAX_ENTRIES) throw new Error('ZIP chỉ chứa tối đa ' + ZIP_MAX_ENTRIES + ' mục.');
    const now = new Date(), when = stamp(now), enc = new TextEncoder(), pics = [];
    const testers = [...new Set(log.map(e => e.tester))];
    const summaryTester = testers.join(', ');
    const boots = Object.fromEntries(log.map(e => [e.boot, e.meta]));
    const records = log.map((e, i) => {
      const {ok, imgs, meta, ...rest} = e;
      const list = imgs.map(p => {
        const base = isAuto(e)
          ? 'images/auto/' + e.expected + '/L' + pad(e.run, 3) + '_' + pad(e.sample, 3) + '_' + (ok ? 'dung' : 'sai_thanh_' + e.recognized) +
            '_b' + e.boot + '_sq' + p.seq
          : 'images/' + pad(i + 1, 3) + '_' + (ok ? 'dung_' : 'sai_') + e.expected +
            (ok ? '' : '_thanh_' + e.recognized) + '_' + p.role + '_b' + e.boot + '_sq' + p.seq;
        pics.push([base + '.png', p.png]);
        if (p.jpg) pics.push([base + '.jpg', p.jpg]);
        return {role: p.role, roles: p.roles, boot: e.boot, seq: p.seq,
                model_png: base + '.png', camera_jpg: p.jpg ? base + '.jpg' : null};
      });
      return {id: i + 1, verdict: ok ? 'dung' : 'sai', ...rest, images: list};
    });
    const events = records.map(r => JSON.stringify(r));
    const fold = t => t.replace(/Đ/g, 'D').replace(/đ/g, 'd').normalize('NFD').replace(/[^A-Za-z0-9_-]/g, '');
    const who = testers.map(fold).filter(Boolean).join('_') || 'test';
    const file = 'danhgia_' + who + '_' + when.slice(0, 16).replace(/[-:]/g, '').replace('T', '_') + '.zip';
    const auto = ofMethod('auto'), extra = [];
    if (auto.length) {
      const L = [...new Set(Object.values(boots).flatMap(meta => meta.labels))], A = autoStats(auto, L);
      const byEntry = new Map(log.map((e, i) => [e, records[i]]));
      extra.push(['auto_samples.csv', enc.encode(csv([
        ['id', 'run', 'sample', 'time', 'tester', 'mode', 'expected', 'predicted', 'predicted_pct', 'correct',
         'raw_top1', 'raw_top1_pct', 'raw_correct', 'gap_ms', 'boot', 'seq', 'board_t_ms', 'infer_ms', 'model_png'],
        ...auto.map(e => {
          const rec = byEntry.get(e), f = e.frames[0];
          return [rec.id, e.run, e.sample, e.time, e.tester, e.mode, e.expected, e.recognized, e.predicted_pct, e.ok ? 1 : 0,
                  e.raw_top1, e.raw_top1_pct, e.raw_ok ? 1 : 0, e.gap_ms, e.boot, f.seq, f.t_ms, f.infer_ms, rec.images[0].model_png];
        }),
      ]))]);
      extra.push(['auto_confusion.csv', enc.encode(csv([
        ['expected \\ predicted', ...A.cols, 'samples', 'correct', 'accuracy_pct'],
        ...A.rows.map(r => [r.l, ...A.cols.map(c => (A.conf[r.l] || {})[c] || 0), r.n, r.ok, (r.ok * 100 / r.n).toFixed(1)]),
      ]))]);
    }
    const settings = {prep_s: PREP_S, samples_per_sign: perSign, gap_ms: gapMs,
                      manual: ofMethod('manual').length, auto: auto.length, auto_runs: new Set(auto.map(e => e.run)).size};
    const blob = zip([
      ['report.html', enc.encode(htmlReport(summaryTester, when, boots, records))],
      ['summary_report.txt', enc.encode('\ufeff' + report(summaryTester, when, boots))],
      ['events.jsonl', enc.encode(events.join('\n') + '\n')],
      ['session.json', enc.encode(JSON.stringify({tester: summaryTester, exported: when, ratings: log.length, modes: MODES, test: settings, ...info, boots}, null, 1))],
      ...extra,
      ...pics,
    ], now);
    const url = URL.createObjectURL(blob);
    clearDownload();
    const a = $('edl');
    a.href = url;
    a.download = file;
    a.hidden = false;
    say('ZIP đã sẵn sàng (' + log.length + ' lần đánh giá, kèm report.html). Chạm Tải ZIP nếu chưa tải được.');
    try { a.click(); } catch (e) { /* the visible link is still available */ }
  }

  /* ---------- start ---------- */

  async function load() {
    if (loading || busy) return;
    loading = true;
    try {
      info = await getJson('/eval');
      const ex = $('ex'), expected = ex.value;
      ex.options.length = 1;
      for (const l of info.labels) ex.add(new Option(name(l), l));
      ex.value = info.labels.includes(expected) ? expected : '';
      mode = -1;
      updateExpectedOptions();
    } catch (e) { /* retry when /state reports a boot with missing metadata */ }
    finally {
      loading = false;
      buttons();
    }
  }

  function canRateLabel(label, modeId) {
    if (label.length !== 1) return true;
    if (/^[0-9]$/.test(label)) return modeId === 0 || (modeId === 1 && label === '5');
    return modeId !== 0;
  }

  // Only the signs that the current mode can recognize can be chosen
  function updateExpectedOptions() {
    if (!S || !info || S.boot !== info.boot || S.mi === mode) return;
    mode = S.mi;
    for (const o of $('ex').options) {
      o.disabled = !canRateLabel(o.value, mode);
      if (o.disabled && $('ex').value === o.value) $('ex').value = '';
    }
    updateProgress();
  }

  evalState = buttons;
  setInterval(() => {
    if (S && S.boot && S.boot !== '00000000' && (!info || S.boot !== info.boot)) load();
    updateExpectedOptions();
  }, 300);

  $('ed').onclick = () => rate(true);
  $('es').onclick = () => rate(false);
  $('eu').onclick = undo;
  $('ez').onclick = exportZip;
  if ($('en')) $('en').onclick = nextLabel;
  $('ex').onchange = updateProgress;
  if (el('emM')) el('emM').onclick = () => setMethod('manual');
  if (el('emA')) el('emA').onclick = () => setMethod('auto');
  if (el('eN')) el('eN').onchange = readInputs;
  if (el('eDly')) el('eDly').onchange = readInputs;
  if (el('eGo')) el('eGo').onclick = startAuto;
  $('edl').onclick = e => {
    if (!e.isTrusted || $('edl').hidden) return;
    saved = true;
    unsavedCount = 0;
    say('Đã chọn tải ' + $('edl').download + '.');
  };
  addEventListener('keydown', e => {
    if (!e || e.ctrlKey || e.metaKey || e.altKey) return;
    if (($('mdl') && !$('mdl').hidden) || ($('wifiModal') && !$('wifiModal').hidden) || ($('cfgModal') && !$('cfgModal').hidden)) return;
    if (($('testWrap') && $('testWrap').hidden) || ($('rateBody') && $('rateBody').hidden)) return;
    const t = e.target;
    if (t && (t.isContentEditable || ['INPUT', 'SELECT', 'TEXTAREA'].includes(t.tagName))) return;
    const k = (e.key || '').toLowerCase();
    if (k === 'd' && !$('ed').disabled) { e.preventDefault(); rate(true); }
    else if (k === 's' && !$('es').disabled) { e.preventDefault(); rate(false); }
    else if (k === 'n' && $('en') && !$('en').disabled) { e.preventDefault(); nextLabel(); }
    else if (k === 'z' && !$('eu').disabled) { e.preventDefault(); undo(); }
    else if (k === 'a' && method === 'auto' && el('eGo') && !el('eGo').disabled) { e.preventDefault(); startAuto(); }
    else if (k === 'escape' && run) { e.preventDefault(); run.stop = true; }
  });
  try {
    $('ew').value = localStorage.getItem(TESTER_KEY) || DEFAULT_TESTER;
  } catch (e) { /* storage can be blocked */ }
  $('ew').oninput = () => {
    try {
      localStorage.setItem(TESTER_KEY, $('ew').value.trim() || DEFAULT_TESTER);
    } catch (e) { /* the inline value still works */ }
  };
  addEventListener('beforeunload', e => { if (!saved) { e.preventDefault(); e.returnValue = ''; } });
  loadSettings();
  setMethod(method);
  load();
})();
