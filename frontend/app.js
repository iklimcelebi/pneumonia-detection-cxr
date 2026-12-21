// PnömoNet web arayüzü. Backend: api.py (FastAPI). Ayrıntılar README'de.
(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const STORE_KEY = 'pnomonet.api';
  const MAX_MB = 15;

  // ---- Sunucu adresi -------------------------------------------------------
  // Öncelik: ?api=… > daha önce kaydedilen adres > sayfanın kendi adresi (api.py sayfayı da sunar)
  function storedApi() {
    try { return localStorage.getItem(STORE_KEY) || ''; } catch { return ''; }
  }
  function saveApi(url) {
    try { url ? localStorage.setItem(STORE_KEY, url) : localStorage.removeItem(STORE_KEY); } catch { /* yok say */ }
  }
  function clean(url) {
    return (url || '').trim().replace(/\/+$/, '');
  }
  const servedByApi = location.protocol.startsWith('http');
  let apiBase = clean(new URLSearchParams(location.search).get('api')) || clean(storedApi());
  const apiUrl = (path) => (apiBase || '') + path;

  // ---- Durum göstergesi ----------------------------------------------------
  const statusBtn = $('status');
  function setStatus(state, text) {
    statusBtn.dataset.state = state;
    $('status-text').textContent = text;
  }

  let health = null;
  async function connect(base) {
    const url = (base || '') + '/api/health';
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 8000);
    try {
      const res = await fetch(url, { signal: ctrl.signal });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (data.status !== 'ok') throw new Error('Beklenmeyen yanıt');
      return data;
    } finally {
      clearTimeout(timer);
    }
  }

  async function init() {
    setStatus('wait', 'Bağlanıyor…');
    // Sayfa api.py'den açıldıysa önce kendi adresi denenir; eski Colab adresleri her oturumda değişir
    const fromQuery = clean(new URLSearchParams(location.search).get('api'));
    const candidates = fromQuery ? [fromQuery] : [...(servedByApi ? [''] : []), clean(storedApi())];
    for (const base of [...new Set(candidates)]) {
      if (!base && !servedByApi) continue;
      try {
        health = await connect(base);
        apiBase = base;
        onConnected();
        return;
      } catch { /* sıradakini dene */ }
    }
    if (!candidates.some(Boolean) && !servedByApi) {
      setStatus('error', 'Sunucu adresi gerekli');
      openSettings();
      return;
    }
    setStatus('error', 'Sunucuya bağlanılamadı');
    openSettings('Sunucuya ulaşılamadı. Colab notebook\'u çalışıyor mu, adres doğru mu?');
  }

  function onConnected() {
    const device = health.device === 'cuda' ? 'GPU' : 'CPU';
    setStatus('ok', `${health.model} · ${device}`);
    $('model-name').textContent = health.model;
    if (health.disclaimer) $('data-note').textContent = health.disclaimer;
    if (health.training) $('train-note').textContent = health.training;
    const test = health.test_metrics || {};
    renderMetrics(test.n ? test : (health.val_metrics || {}), Boolean(test.n));
    loadExamples();
  }

  // ---- Model başarısı ------------------------------------------------------
  const pct = (x, digits = 1) =>
    '%' + (x * 100).toLocaleString('tr-TR', { minimumFractionDigits: digits, maximumFractionDigits: digits });
  const dec = (x) => x.toLocaleString('tr-TR', { minimumFractionDigits: 3, maximumFractionDigits: 3 });

  function renderMetrics(m, isTest) {
    const items = [
      ['F1 (zatürre)', m.f1], ['Recall', m.recall], ['Precision', m.precision], ['ROC-AUC', m.roc_auc],
    ].filter(([, v]) => typeof v === 'number');
    if (!items.length) return;
    const grid = $('metric-grid');
    grid.replaceChildren(...items.map(([k, v]) => {
      const div = document.createElement('div');
      const dt = document.createElement('dt'); dt.textContent = k;
      const dd = document.createElement('dd'); dd.textContent = dec(v);
      div.append(dt, dd);
      return div;
    }));
    $('metrics-note').textContent = m.n ? `(${m.n.toLocaleString('tr-TR')} görüntü, eğitimde kullanılmadı)` : '';
    $('metrics-title').textContent = isTest ? 'Test setindeki başarı' : 'Doğrulama setindeki başarı';
    if (isTest) {
      $('metrics-plain').textContent = m.plain ||
        (`${m.pneumonia} zatürre röntgeninin ${m.caught} tanesini yakaladı; ` +
         `${m.normal} normal röntgenin ${m.false_alarms} tanesinde yanlış alarm verdi.`);
      $('metrics-plain').hidden = false;
    }
    $('metrics').hidden = false;
  }

  // ---- Örnekler ------------------------------------------------------------
  async function loadExamples() {
    try {
      const res = await fetch(apiUrl('/api/examples'));
      if (!res.ok) return;
      const list = await res.json();
      if (!list.length) return;
      const grid = $('examples');
      grid.replaceChildren(...list.map((ex) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'example';
        btn.setAttribute('aria-pressed', 'false');
        btn.setAttribute('aria-label', `Örnek röntgen: ${ex.label}`);
        const img = document.createElement('img');
        img.src = apiUrl(ex.url);
        img.alt = '';
        img.loading = 'lazy';
        const tag = document.createElement('span');
        tag.textContent = ex.label;
        btn.append(img, tag);
        btn.addEventListener('click', () => runExample(ex, btn));
        return btn;
      }));
      $('examples-block').hidden = false;
    } catch { /* örnekler isteğe bağlı */ }
  }

  async function runExample(ex, btn) {
    document.querySelectorAll('.example').forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
    try {
      const res = await fetch(apiUrl(ex.url));
      if (!res.ok) throw new Error();
      const blob = await res.blob();
      analyze(new File([blob], `${ex.id}.jpeg`, { type: blob.type || 'image/jpeg' }));
    } catch {
      showError('Örnek görüntü yüklenemedi.');
    }
  }

  // ---- Dosya seçme ---------------------------------------------------------
  const dropzone = $('dropzone');
  const fileInput = $('file-input');

  fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) pickFile(fileInput.files[0]);
    fileInput.value = '';
  });
  ['dragenter', 'dragover'].forEach((t) => dropzone.addEventListener(t, (e) => {
    e.preventDefault();
    dropzone.classList.add('drag');
  }));
  ['dragleave', 'drop'].forEach((t) => dropzone.addEventListener(t, (e) => {
    e.preventDefault();
    dropzone.classList.remove('drag');
  }));
  dropzone.addEventListener('drop', (e) => {
    const f = e.dataTransfer.files[0];
    if (f) pickFile(f);
  });
  // Sayfanın başka bir yerine bırakılan dosya tarayıcıda açılmasın
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => e.preventDefault());

  function pickFile(file) {
    if (!/^image\/(jpeg|png)$/.test(file.type)) {
      showError('Yalnızca JPEG veya PNG görüntü yükleyebilirsiniz.');
      return;
    }
    if (file.size > MAX_MB * 1024 * 1024) {
      showError(`Dosya ${MAX_MB} MB'tan büyük olamaz.`);
      return;
    }
    document.querySelectorAll('.example').forEach((b) => b.setAttribute('aria-pressed', 'false'));
    analyze(file);
  }

  // ---- Analiz --------------------------------------------------------------
  let lastFile = null;
  let currentUrl = null;
  let requestId = 0;

  function show(state) {
    for (const id of ['state-empty', 'state-loading', 'state-error', 'result']) {
      $(id).hidden = id !== state;
    }
  }

  function showError(msg) {
    $('error-text').textContent = msg;
    $('retry').hidden = !lastFile;
    show('state-error');
  }

  async function analyze(file) {
    if (statusBtn.dataset.state !== 'ok') {
      openSettings('Önce sunucuya bağlanın.');
      return;
    }
    lastFile = file;
    const id = ++requestId;
    if (currentUrl) URL.revokeObjectURL(currentUrl);
    currentUrl = URL.createObjectURL(file);
    $('loading-img').src = currentUrl;
    show('state-loading');
    if (window.matchMedia('(max-width: 860px)').matches) {
      $('result-title').scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    const body = new FormData();
    body.append('file', file);
    try {
      const res = await fetch(apiUrl('/api/predict'), { method: 'POST', body });
      const data = await res.json().catch(() => ({}));
      if (id !== requestId) return;               // bu arada yeni bir görüntü seçildi
      if (!res.ok) throw new Error(data.detail || `Sunucu hatası (${res.status})`);
      render(data, currentUrl);
    } catch (err) {
      if (id !== requestId) return;
      const offline = err instanceof TypeError;    // ağ hatası: sunucu kapanmış olabilir
      if (offline) setStatus('error', 'Bağlantı koptu');
      showError(offline
        ? 'Sunucuya ulaşılamadı. Colab oturumu kapanmış olabilir; notebook\'u yeniden çalıştırıp yeni adresi girin.'
        : err.message);
    }
  }
  $('retry').addEventListener('click', () => lastFile && analyze(lastFile));

  function render(data, imgUrl) {
    const pneu = data.prediction === 'PNEUMONIA';
    const p = data.probabilities.pneumonia;
    const t = data.threshold;

    const verdict = $('verdict');
    verdict.dataset.pred = data.prediction;
    $('verdict-value').textContent = pneu ? 'Zatürre' : 'Normal';

    $('prob-value').textContent = pct(p);
    const fill = $('gauge-fill');
    fill.classList.toggle('pneu', pneu);
    fill.style.width = '0';
    requestAnimationFrame(() => requestAnimationFrame(() => { fill.style.width = `${(p * 100).toFixed(2)}%`; }));
    $('gauge-threshold').style.left = `${t * 100}%`;
    $('threshold-label').textContent = `karar eşiği ${pct(t, 0)}`;

    // Görüntü ve ısı haritası aynı en-boy oranında üst üste
    const [w, h] = data.image_size;
    const frame = $('viewer-frame');
    frame.style.aspectRatio = `${w} / ${h}`;
    frame.style.width = `min(100%, ${Math.round(520 * w / h)}px)`;
    $('img-original').src = imgUrl;
    $('img-heat').src = data.heatmap;
    applyOpacity();

    $('explanation').textContent = pneu
      ? 'Isı haritasındaki kırmızı ve sarı bölgeler, modelin "zatürre" kararına en çok katkı veren alanlardır. Bu bölgelerin akciğer alanlarında olması beklenir.'
      : 'Model belirgin bir zatürre bulgusu görmedi. Isı haritası her görüntüde kendi içinde ölçeklendiği için yine renkli görünebilir; buradaki bölgeler yalnızca görüntüdeki en güçlü (ama zayıf) zatürre sinyalini gösterir.';
    $('meta').textContent = `Normal ${pct(data.probabilities.normal)} · Zatürre ${pct(p)} · ${data.elapsed_ms} ms`;

    show('result');
  }

  const opacity = $('heat-opacity');
  function applyOpacity() { $('img-heat').style.opacity = String(opacity.value / 100); }
  opacity.addEventListener('input', applyOpacity);

  // ---- Ayarlar -------------------------------------------------------------
  const dialog = $('settings');
  function openSettings(msg = '') {
    $('api-url').value = apiBase || (servedByApi ? location.origin : '');
    const m = $('settings-msg');
    m.textContent = msg;
    m.classList.toggle('error', Boolean(msg));
    if (!dialog.open) dialog.showModal();
  }
  statusBtn.addEventListener('click', () => openSettings());
  $('settings-cancel').addEventListener('click', () => dialog.close());

  $('settings-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const url = clean($('api-url').value);
    const m = $('settings-msg');
    if (!url && !servedByApi) {
      m.textContent = 'Bir adres girin.';
      m.classList.add('error');
      return;
    }
    m.textContent = 'Bağlanılıyor…';
    m.classList.remove('error');
    $('settings-save').disabled = true;
    try {
      const target = url === location.origin ? '' : url;
      health = await connect(target);
      apiBase = target;
      saveApi(target);
      dialog.close();
      onConnected();
    } catch {
      m.textContent = 'Bu adrese bağlanılamadı. Adresin sonunda / olmadan, https:// ile başlayarak yazın.';
      m.classList.add('error');
    } finally {
      $('settings-save').disabled = false;
    }
  });

  init();
})();
