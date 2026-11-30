/**
 * AI Web — popup.js
 * Controller chính của Extension Popup
 * 
 * Kiến trúc:
 *  - ApiService     : Giao tiếp với Backend FastAPI
 *  - StateManager   : Quản lý state toàn cục
 *  - UIController   : Cập nhật DOM
 *  - DeepfakeModule : Logic hiển thị Deepfake results
 *  - PhishingModule : Logic hiển thị Phishing results
 *  - XAIModule      : Hiển thị giải thích AI
 */

// ============================================================
// CONFIG — Thay đổi API_BASE_URL khi deploy backend
// ============================================================
const CONFIG = {
  API_BASE_URL: 'http://localhost:8000',
  ENDPOINTS: {
    health: '/health',
    deepfake: '/api/v1/deepfake/analyze',
    videoDeepfake: '/api/v1/deepfake/video/analyze',
    phishing: '/api/v1/phishing/analyze',
    fusion: '/api/v1/fusion/analyze',
  },
  RISK_THRESHOLD: 70,
};

// ============================================================
// STATE
// ============================================================
const State = {
  currentUrl: '',
  scanMode: 'full',
  isScanning: false,
  mediaItems: [],
  currentTabId: null,
  mediaMode: 'image',
  mediaFilter: '',
  selectedImages: new Set(),
  imageRegions: new Map(),
  selectedVideo: null,
  mediaResults: new Map(),
  mediaAbortController: null,
  mediaSessionId: null,
  mediaActiveId: null,
  mediaProgress: '',
  mediaNotice: '',
  mediaStageDetail: '',
  mediaQueueIds: [],
  mediaStatuses: new Map(),
  mediaStartedAt: 0,
  mediaSegment: null,
  scannerTabMode: false,
  scannerTabId: null,
  mediaTimer: null,
  results: null,
  settings: {
    apiEndpoint: CONFIG.API_BASE_URL,
    enableDeepfake: true,
    enablePhishing: true,
    autoScan: false,
    showXai: true,
    riskThreshold: CONFIG.RISK_THRESHOLD,
  },
};

if (typeof chrome !== 'undefined' && chrome.runtime?.onMessage) {
  chrome.runtime.onMessage.addListener((message, sender) => {
    if (message?.action !== 'mediaItemsChanged' || sender.tab?.id !== State.currentTabId || !Array.isArray(message.media)) return;
    State.mediaItems = message.media;
    const liveIds = new Set(message.media.map(item => item.id));
    State.selectedImages = new Set([...State.selectedImages].filter(id => liveIds.has(id)));
    State.imageRegions = new Map([...State.imageRegions].filter(([id]) => liveIds.has(id)));
    if (State.selectedVideo && !liveIds.has(State.selectedVideo)) State.selectedVideo = null;
    const scanner = document.getElementById('deepfakeDetailContent');
    if (scanner?.querySelector('.scanner-panel')) renderMediaScanner();
  });
}

const YuNetClientFilter = {
  sessionPromise: null,
  initializationMs: null,
  threshold: 0.60,
  async session() {
    if (!globalThis.ort) throw new Error('ONNX Runtime Web chưa được tải.');
    if (!this.sessionPromise) {
      ort.env.wasm.wasmPaths = chrome.runtime.getURL('vendor/ort/');
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      const started = performance.now();
      this.sessionPromise = ort.InferenceSession.create(
        chrome.runtime.getURL('vendor/face_detection_yunet_2026may.onnx'),
        { executionProviders: ['wasm'], graphOptimizationLevel: 'all' },
      ).then(session => {
        this.initializationMs = performance.now() - started;
        return session;
      }).catch(error => {
        this.sessionPromise = null;
        throw error;
      });
    }
    return this.sessionPromise;
  },
  async hasFace(imageData) {
    const session = await this.session();
    const started = performance.now();
    const srcWidth = imageData.width, srcHeight = imageData.height;
    const scale = Math.min(1, 320 / Math.max(srcWidth, srcHeight));
    const width = Math.max(32, Math.ceil(srcWidth * scale / 32) * 32);
    const height = Math.max(32, Math.ceil(srcHeight * scale / 32) * 32);
    const input = new Float32Array(3 * width * height);
    const rgba = imageData.data;
    for (let y = 0; y < height; y++) {
      const sourceY = Math.min(srcHeight - 1, Math.floor(y / scale));
      for (let x = 0; x < width; x++) {
        const sourceX = Math.min(srcWidth - 1, Math.floor(x / scale));
        const pixel = (sourceY * srcWidth + sourceX) * 4;
        const offset = y * width + x;
        input[offset] = rgba[pixel + 2];
        input[width * height + offset] = rgba[pixel + 1];
        input[2 * width * height + offset] = rgba[pixel];
      }
    }
    const outputs = await session.run({ input: new ort.Tensor('float32', input, [1, 3, height, width]) });
    const proposals = [];
    for (const stride of [8, 16, 32]) {
      const featureWidth = width / stride;
      const cls = outputs[`cls_${stride}`].data;
      const obj = outputs[`obj_${stride}`].data;
      const boxes = outputs[`bbox_${stride}`].data;
      for (let index = 0; index < cls.length; index++) {
        const score = Math.sqrt(Math.max(0, Math.min(1, cls[index])) * Math.max(0, Math.min(1, obj[index])));
        if (score < this.threshold) continue;
        const row = Math.floor(index / featureWidth), col = index % featureWidth;
        const centerX = (col + boxes[index * 4]) * stride;
        const centerY = (row + boxes[index * 4 + 1]) * stride;
        const boxWidth = Math.exp(Math.max(-10, Math.min(10, boxes[index * 4 + 2]))) * stride;
        const boxHeight = Math.exp(Math.max(-10, Math.min(10, boxes[index * 4 + 3]))) * stride;
        proposals.push({
          x: (centerX - boxWidth / 2) / scale,
          y: (centerY - boxHeight / 2) / scale,
          w: boxWidth / scale,
          h: boxHeight / scale,
          score,
        });
      }
    }
    proposals.sort((a, b) => b.score - a.score);
    const kept = [];
    for (const candidate of proposals.slice(0, 5000)) {
      const overlaps = kept.some(other => {
        const left = Math.max(candidate.x, other.x), top = Math.max(candidate.y, other.y);
        const right = Math.min(candidate.x + candidate.w, other.x + other.w);
        const bottom = Math.min(candidate.y + candidate.h, other.y + other.h);
        const intersection = Math.max(0, right - left) * Math.max(0, bottom - top);
        const union = candidate.w * candidate.h + other.w * other.h - intersection;
        return union > 0 && intersection / union > 0.30;
      });
      if (!overlaps) kept.push(candidate);
      if (kept.length >= 50) break;
    }
    return { found: kept.length > 0, elapsedMs: performance.now() - started, faceCount: kept.length };
  },
};

function buildSafePagePayload(pageUrl, domFeatures = {}, htmlSnapshot = '') {
  const parsed = new URL(pageUrl);
  if (!['http:', 'https:'].includes(parsed.protocol) || !parsed.hostname) {
    throw new Error('Trang này không cung cấp địa chỉ HTTP hoặc HTTPS để quét.');
  }
  const original = String(pageUrl || '');
  const path = parsed.pathname || '/';
  const queryParameterCount = parsed.search ? parsed.search.slice(1).split('&').filter(Boolean).length : 0;
  const metrics = {
    url_length: Math.min(4096, original.length),
    path_length: Math.min(4096, path.length),
    path_depth: Math.min(128, path.split('/').filter(Boolean).length),
    query_parameter_count: Math.min(256, queryParameterCount),
    special_character_count: Math.min(4096, [...original].filter(ch => !/[\p{L}\p{N}./:?&=#%-]/u.test(ch)).length),
  };
  const modelUrl = new URL(parsed.href);
  modelUrl.username = '';
  modelUrl.password = '';
  modelUrl.hash = '';
  for (const key of [...modelUrl.searchParams.keys()]) {
    if (/(token|session|auth|pass|email|phone|otp|secret|api.?key|access.?key|user.?id|verification|code)/i.test(key)) {
      modelUrl.searchParams.set(key, '[redacted]');
    }
  }
  parsed.username = '';
  parsed.password = '';
  parsed.pathname = '/';
  parsed.search = '';
  parsed.hash = '';
  const safeDom = { ...(domFeatures || {}), page_url_metrics: metrics };
  delete safeDom.page_text;
  return { url: parsed.origin + '/', model_url: modelUrl.href, dom: safeDom,
    html_snapshot: String(htmlSnapshot || '').slice(0, 1_000_000) };
}

function confirmRemotePageSubmission(includeMedia = false) {
  let endpoint;
  try { endpoint = new URL(State.settings.apiEndpoint); }
  catch { throw new Error('API Endpoint khong hop le.'); }
  const localHosts = new Set(['localhost', '127.0.0.1', '[::1]']);
  if (localHosts.has(endpoint.hostname)) return true;
  const mediaNotice = includeMedia ? ' và media bạn đã chọn' : '';
  return window.confirm(`Tiện ích sẽ gửi URL đã khử thông tin nhạy cảm, HTML/DOM đã lọc, văn bản trang${mediaNotice} tới API từ xa. Không gửi giá trị trường nhập hoặc cookie. Bạn có đồng ý tiếp tục?`);
}

function confirmRemoteMediaSubmission(mediaType) {
  let endpoint;
  try { endpoint = new URL(State.settings.apiEndpoint); }
  catch { throw new Error('API Endpoint không hợp lệ.'); }
  if (['localhost', '127.0.0.1', '[::1]'].includes(endpoint.hostname)) return true;
  return window.confirm(`Tiện ích sẽ gửi ${mediaType} cùng địa chỉ trang đã rút gọn (chỉ tên miền) tới API từ xa để phân tích. Không gửi cookie hoặc giá trị trường nhập. Bạn có đồng ý tiếp tục?`);
}

function redactPhishingResultForStorage(result) {
  if (!result || typeof result !== 'object') return result;
  const copy = JSON.parse(JSON.stringify(result));
  if (copy.content_analysis) delete copy.content_analysis.title;
  return copy;
}

// ============================================================
// API SERVICE — Swap ra model thật ở đây
// ============================================================
const ApiService = {
  async checkHealth(baseUrl) {
    const res = await fetch(`${baseUrl}${CONFIG.ENDPOINTS.health}`, {
      signal: AbortSignal.timeout(3000),
    });
    return res.json();
  },

  /**
   * Phân tích Deepfake
   * @param {string} pageUrl - URL của trang
   * @param {Array}  mediaItems - [{src, type}] danh sách hình ảnh/video
   * @returns {DeepfakeResult}
   */
  async startMediaSession(mode, signal) {
    const res = await fetch(`${State.settings.apiEndpoint}/api/v1/deepfake/session`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode }),
      signal: combineRequestTimeout(signal),
    });
    const body = await res.json();
    if (!res.ok) {
      const error = new Error(body.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return body.session_id;
  },

  async finishMediaSession(sessionId) {
    if (!sessionId) return;
    try {
      await fetch(`${State.settings.apiEndpoint}/api/v1/deepfake/session/${encodeURIComponent(sessionId)}`, {
        method: 'DELETE',
        signal: AbortSignal.timeout(3000),
      });
    } catch { /* Session expires server-side if the connection was lost. */ }
  },

  async analyzeDeepfake(pageUrl, mediaItems, signal, sessionId) {
    const safePage = buildSafePagePayload(pageUrl);
    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.deepfake}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Scan-Session-ID': sessionId },
      body: JSON.stringify({ url: safePage.url, media: mediaItems }),
      signal: combineRequestTimeout(signal),
    });
    const payload = await res.json();
    if (!res.ok) {
      const error = new Error(payload.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return payload;
  },

  async analyzeVideo(pageUrl, payload, signal) {
    const safePage = buildSafePagePayload(pageUrl);
    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.videoDeepfake}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url: safePage.url, ...payload }),
      signal: combineRequestTimeout(signal),
    });
    const body = await res.json();
    if (!res.ok) {
      const error = new Error(body.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return body;
  },

  /**
   * Phân tích Phishing/Scam
   * @param {string} pageUrl - URL đầy đủ
   * @param {string} pageContent - Nội dung text của trang (từ content script)
   * @param {object} domFeatures - Đặc trưng DOM (forms, links, etc.)
   * @returns {PhishingResult}
   */
  async analyzePhishing(pageUrl, pageContent, domFeatures, htmlSnapshot = '') {
    const safePage = buildSafePagePayload(pageUrl, domFeatures, htmlSnapshot);
    if (!confirmRemotePageSubmission()) throw new Error('Đã hủy gửi dữ liệu trang tới API từ xa.');

    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.phishing}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url: safePage.url, model_url: safePage.model_url,
        content: pageContent, html_snapshot: safePage.html_snapshot, dom: safePage.dom }),
      signal: AbortSignal.timeout(65000),
    });
    const body = await res.json();
    if (!res.ok) {
      const error = new Error(body.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return body;
  },

  async analyzeFusion(pageUrl, mediaItems, pageData) {
    const safePage = buildSafePagePayload(pageUrl, pageData.dom || {}, pageData.html_snapshot || '');
    if (!confirmRemotePageSubmission(true)) throw new Error('Đã hủy gửi dữ liệu trang tới API từ xa.');
    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.fusion}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url: safePage.url, model_url: safePage.model_url, media: mediaItems,
        content: pageData.content || '', html_snapshot: safePage.html_snapshot, dom: safePage.dom }),
      signal: AbortSignal.timeout(65000),
    });
    const body = await res.json();
    if (!res.ok) {
      const error = new Error(body.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return body;
  },
};

function combineRequestTimeout(signal) {
  const timeout = AbortSignal.timeout(65000);
  return signal ? AbortSignal.any([signal, timeout]) : timeout;
}

function isRetryableScanError(error) {
  if (!error || error.name === 'AbortError') return false;
  return error.name === 'TimeoutError' || error instanceof TypeError ||
    error.status === 408 || error.status === 429 || (error.status >= 500 && error.status <= 599);
}

// ============================================================
// RISK HELPERS
// ============================================================
function getRiskLevel(score) {
  if (score >= 70) return 'danger';
  if (score >= 40) return 'warning';
  return 'safe';
}

function getPipelineStatusLabel(status) {
  return ({ COMPLETED: 'Hoàn tất', PARTIAL: 'Phân tích một phần', NO_DATA: 'Thiếu dữ liệu đầu vào', MODEL_NOT_CONFIGURED: 'Chưa cấu hình model',
    MODEL_ERROR: 'Model gặp lỗi', PROCESSING: 'Đang xử lý', MOCK: 'MOCK · kiểm thử tích hợp', CANCELLED: 'Đã hủy', API_UNAVAILABLE: 'API không khả dụng',
    UNAVAILABLE: 'Không khả dụng', UNVALIDATED: 'Chưa được kiểm định', VALIDATED: 'Đã được kiểm định', NOT_AVAILABLE: 'Chưa có dữ liệu', UNKNOWN: 'Chưa xác định',
    COMPLETED_WITH_WARNINGS: 'Hoàn tất kèm cảnh báo' })[status] || String(status || 'Chưa rõ trạng thái');
}

function getRiskLabel(score) {
  if (score >= 70) return 'Rủi ro cao';
  if (score >= 40) return 'Cần chú ý';
  return 'Rủi ro thấp';
}

function getScoreColor(score) {
  if (score >= 70) return 'score-danger';
  if (score >= 40) return 'score-warning';
  return 'score-safe';
}

function getBarClass(score) {
  if (score >= 70) return 'bar-danger';
  if (score >= 40) return 'bar-warning';
  return 'bar-safe';
}

function getXaiColor(weight, direction) {
  if (direction === 'negative') return `rgba(16,185,129,${0.3 + weight * 0.7})`;
  if (weight > 0.3) return `rgba(244,63,94,${0.3 + weight * 0.7})`;
  return `rgba(245,158,11,${0.3 + weight * 0.7})`;
}

// ============================================================
// RING ANIMATION (SVG circle)
// ============================================================
function animateRing(score, level) {
  const ring = document.getElementById('ringFill');
  const val = document.getElementById('gaugeValue');
  const circle = document.getElementById('riskCircle');
  const total = 238.76; // 2 * π * r (r=38)

  // Gradient color per level
  const gradMap = { safe: 'url(#ringGradSafe)', warning: 'url(#ringGradWarn)', danger: 'url(#ringGradDanger)' };
  ring.setAttribute('stroke', gradMap[level] || 'url(#ringGrad)');

  const offset = total - (score / 100) * total;
  setTimeout(() => {
    ring.style.strokeDashoffset = offset;
    circle.className = `risk-score-circle ${level}`;

    let current = 0;
    const step = score / 40;
    const timer = setInterval(() => {
      current = Math.min(current + step, score);
      val.textContent = Math.round(current);
      if (current >= score) clearInterval(timer);
    }, 25);
  }, 80);
}

// ============================================================
// UI CONTROLLER
// ============================================================
const UI = {
  showMainView() {
    document.getElementById('mainView').style.display = 'flex';
    document.getElementById('deepfakeDetailView').style.display = 'none';
    document.getElementById('phishingDetailView').style.display = 'none';
    document.getElementById('settingsView').style.display = 'none';
  },

  showView(viewId) {
    document.getElementById('mainView').style.display = 'none';
    document.getElementById('deepfakeDetailView').style.display = 'none';
    document.getElementById('phishingDetailView').style.display = 'none';
    document.getElementById('settingsView').style.display = 'none';
    document.getElementById(viewId).style.display = 'flex';
  },

  setUrl(url) {
    const el = document.getElementById('currentUrl');
    try {
      const parsed = new URL(url);
      el.textContent = parsed.hostname;
      el.title = parsed.hostname;
      const https = document.getElementById('httpsLabel');
      if (https) {
        https.textContent = parsed.protocol === 'https:' ? 'HTTPS' : 'HTTP';
        https.className = `https-label ${parsed.protocol === 'https:' ? 'secure' : 'insecure'}`;
      }
    } catch {
      el.textContent = 'Trang này không hỗ trợ quét';
      el.title = '';
      const https = document.getElementById('httpsLabel');
      if (https) { https.textContent = 'N/A'; https.className = 'https-label'; }
    }
  },

  setPageInfo(tab) {
    this.setUrl(tab?.url || '');
    const title = document.getElementById('siteTitle');
    if (title) {
      title.textContent = String(tab?.title || '').trim() || 'Chưa có tiêu đề trang';
      title.title = title.textContent;
    }
  },

  setAnalyzing() {
    const badge = document.getElementById('riskBadge');
    const urlDot = document.getElementById('urlStatusDot');

    badge.textContent = 'Đang quét...';
    badge.className = 'risk-badge';
    document.getElementById('gaugeValue').textContent = '--';
    document.getElementById('riskStatusDot').className = 'status-dot analyzing';
    document.getElementById('riskStatusText').textContent = 'Đang phân tích trang...';
    document.getElementById('riskCard').className = 'risk-card';
    document.getElementById('riskCircle').className = 'risk-score-circle';
    urlDot.className = 'url-status';

    // Reset sub-scores
    document.getElementById('deepfakeSubVal').textContent = '--';
    document.getElementById('phishingSubVal').textContent = '--';
    document.getElementById('deepfakeSubBar').style.width = '0%';
    document.getElementById('phishingSubBar').style.width = '0%';

    // Reset ring
    const ring = document.getElementById('ringFill');
    if (ring) ring.style.strokeDashoffset = '238.76';

    ['deepfake', 'phishing'].forEach(m => {
      document.getElementById(`${m}Status`).innerHTML = '<div class="status-dot analyzing"></div>';
      document.getElementById(`${m}Body`).innerHTML = '<div class="module-idle-state">Đang phân tích...</div>';
    });

    document.getElementById('xaiPanel').style.display = 'none';
  },

  renderOverallResult(deepfakeResult = {}, phishingResult = {}, fusionResult = {}) {
    const branchScore = result => result?.status === 'COMPLETED'
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)
      && Number.isFinite(result.overall_score) ? result.overall_score : null;
    const df = branchScore(deepfakeResult);
    const ph = branchScore(phishingResult);
    const combined = fusionResult.fusion_score_available === true
      && fusionResult.assessment_status === 'VALIDATED'
      && fusionResult.fusion_validation_status === 'VALIDATED'
      && fusionResult.status === 'COMPLETED'
      && ['CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(fusionResult.score_type)
      && Number.isFinite(fusionResult.combined_score)
      ? fusionResult.combined_score : null;
    const assessmentStatus = fusionResult.assessment_status || fusionResult.status || 'MODEL_NOT_CONFIGURED';
    const statusLabel = ({
      UNVALIDATED: 'Đánh giá tổng hợp chưa được kiểm định', UNAVAILABLE: 'Đánh giá tổng hợp không khả dụng',
      VALIDATED: 'Đánh giá tổng hợp đã kiểm định', ERROR: 'Lỗi đánh giá tổng hợp',
    })[assessmentStatus] || getPipelineStatusLabel(assessmentStatus);
    const riskCard = document.getElementById('riskCard');
    const badge = document.getElementById('riskBadge');
    const dot = document.getElementById('riskStatusDot');
    const text = document.getElementById('riskStatusText');
    document.getElementById('urlStatusDot').className = 'url-status';
    if (combined === null) {
      riskCard.className = 'risk-card';
      badge.className = 'risk-badge';
      badge.textContent = statusLabel;
      dot.className = `status-dot ${fusionResult.status === 'PROCESSING' ? 'analyzing' : 'idle'}`;
      text.textContent = fusionResult.overall_assessment?.summary || fusionResult.recommendation || statusLabel;
      document.getElementById('gaugeValue').textContent = '--';
      document.getElementById('ringFill').style.strokeDashoffset = '238.76';
    } else {
      const suppliedLevel = String(fusionResult.risk_level || '').toLowerCase();
      const level = ['safe', 'warning', 'danger'].includes(suppliedLevel) ? suppliedLevel : getRiskLevel(combined);
      const riskLabel = ({ safe: 'Rủi ro thấp', low: 'Rủi ro thấp', warning: 'Cần chú ý', medium: 'Cần chú ý', danger: 'Rủi ro cao', high: 'Rủi ro cao', critical: 'Rủi ro nghiêm trọng' })[suppliedLevel]
        || fusionResult.risk_level || getRiskLabel(combined);
      riskCard.className = `risk-card ${level}`;
      badge.className = `risk-badge ${level}`;
      badge.textContent = riskLabel;
      document.getElementById('urlStatusDot').className = `url-status ${level}`;
      dot.className = `status-dot ${level}`;
      text.textContent = `${riskLabel} · ${combined.toFixed(1)}/100`;
      animateRing(combined, level);
    }
    for (const [name, score] of [['deepfake', df], ['phishing', ph]]) {
      const value = document.getElementById(`${name}SubVal`);
      const bar = document.getElementById(`${name}SubBar`);
      if (score === null) {
        value.textContent = getPipelineStatusLabel((name === 'deepfake' ? deepfakeResult : phishingResult).status || 'NO_DATA');
        value.className = 'sub-score-val';
        bar.style.width = '0%';
      } else {
        value.textContent = score.toFixed(1);
        value.className = 'sub-score-val';
        bar.style.width = `${score}%`;
        bar.className = 'progress-fill';
        bar.style.background = 'var(--indigo)';
      }
    }
  },

  renderSingleBranchResult(name, result) {
    const score = result?.status === 'COMPLETED'
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result?.score_type)
      && Number.isFinite(result?.overall_score) ? result.overall_score : null;
    const label = score === null
      ? `${getPipelineStatusLabel(result?.status || 'MODEL_NOT_CONFIGURED')}${name === 'phishing' && result?.heuristic_analysis ? ' · chỉ có luật heuristic' : ''}`
      : `${score.toFixed(1)}/100 · điểm model`;
    document.getElementById('riskCard').className = 'risk-card';
    document.getElementById('riskBadge').className = 'risk-badge';
    document.getElementById('riskBadge').textContent = label;
    document.getElementById('riskStatusDot').className = 'status-dot idle';
    document.getElementById('riskStatusText').textContent = 'Điểm từ một mô-đun; chưa có đánh giá tổng hợp.';
    document.getElementById('gaugeValue').textContent = '--';
    document.getElementById('ringFill').style.strokeDashoffset = '238.76';
    for (const branch of ['deepfake', 'phishing']) {
      const selected = branch === name;
      const value = document.getElementById(`${branch}SubVal`);
      const bar = document.getElementById(`${branch}SubBar`);
      value.textContent = selected && score !== null ? score.toFixed(0) : selected ? getPipelineStatusLabel(result?.status || 'MODEL_NOT_CONFIGURED') : '--';
      if (selected && score !== null) {
        value.className = 'sub-score-val';
        bar.style.width = `${score}%`;
        bar.className = 'progress-fill';
        bar.style.background = 'var(--indigo)';
      } else bar.style.width = '0%';
    }
  },

  renderDeepfakeModule(result = {}) {
    const score = result.status === 'COMPLETED'
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)
      && Number.isFinite(result.overall_score) ? result.overall_score : null;
    const level = 'idle';
    const card = document.getElementById('deepfakeCard');
    card.className = `module-card ${level}`;
    document.getElementById('deepfakeStatus').innerHTML = `<div class="status-dot ${result.status === 'PROCESSING' ? 'analyzing' : level}"></div>`;
    const heatmap = (result.items || []).flatMap(item => item.artifacts || []).find(value => typeof value === 'string' && value.startsWith('data:image/jpeg;base64,'));
    const heatmapView = heatmap ? `<img src="${escapeHtml(heatmap)}" alt="Bản đồ Grad-CAM" style="display:block;max-width:100%;max-height:180px;margin:8px auto;border-radius:8px" />` : '';
    document.getElementById('deepfakeCount').textContent = score === null
      ? getPipelineStatusLabel(result.status || 'NO_DATA')
      : `${result.media_count ?? 0} mục · ${result.flagged_count ?? 0} bị gắn cờ${result.status === 'MOCK' ? ' · MOCK' : ''}`;
    document.getElementById('deepfakeBody').innerHTML = score === null
      ? `<div class="module-idle-state">${escapeHtml(result.error || getPipelineStatusLabel(result.status || 'NO_DATA'))}</div>`
      : `<div class="module-score-display"><span class="module-score-val">${score.toFixed(1)}</span><span class="module-score-label">Điểm model / 100 · ${escapeHtml(result.classification || 'chưa phân loại')}</span></div><div class="mini-bar"><div class="mini-bar-fill" style="width:${score}%;background:var(--indigo)"></div></div>${heatmapView}`;
  },

  renderPhishingModule(result = {}) {
    const score = result.status === 'COMPLETED'
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)
      && Number.isFinite(result.overall_score) ? result.overall_score : null;
    const heuristic = result.heuristic_analysis;
    const level = 'idle';
    document.getElementById('phishingCard').className = `module-card ${level}`;
    document.getElementById('phishingStatus').innerHTML = `<div class="status-dot ${result.status === 'PROCESSING' ? 'analyzing' : level}"></div>`;
    document.getElementById('phishingSignals').textContent = score === null
      ? `${getPipelineStatusLabel(result.status || 'NO_DATA')}${heuristic ? ` · ${result.rule_indicators?.length || 0} dấu hiệu theo luật` : ''}`
      : `${result.signals_count ?? 0} tín hiệu${result.status === 'MOCK' ? ' · MOCK' : ''}`;
    document.getElementById('phishingBody').innerHTML = score === null
      ? `<div class="module-idle-state">${escapeHtml(result.error || getPipelineStatusLabel(result.status || 'NO_DATA'))}</div>${heuristic && Number.isFinite(Number(heuristic.score)) ? `<div class="module-score-display"><span class="module-score-val">${Number(heuristic.score).toFixed(0)}</span><span class="module-score-label">Điểm heuristic / 100 · ${escapeHtml(heuristic.risk_level || 'tạm thời')} · không phải xác suất hay điểm model</span></div><div class="empty-detail-desc">${escapeHtml(heuristic.disclaimer || 'Điểm thấp không đủ để kết luận trang an toàn.')}</div>` : ''}`
      : `<div class="module-score-display"><span class="module-score-val">${score.toFixed(1)}</span><span class="module-score-label">Điểm model / 100 · ${escapeHtml(result.classification || 'chưa phân loại')}</span></div><div class="mini-bar"><div class="mini-bar-fill" style="width:${score}%;background:var(--indigo)"></div></div>`;
  },

  renderXAI(deepfakeResult, phishingResult, fusionResult = {}) {
    if (!State.settings.showXai) return;

    const panel = document.getElementById('xaiPanel');
    panel.style.display = 'block';
    const container = document.getElementById('xaiFactors');
    const bundleMarkup = (title, bundle, source) => {
      if (!bundle) return '';
      const items = Array.isArray(bundle.items) ? bundle.items : [];
      const status = escapeHtml(getPipelineStatusLabel(bundle.status || 'NOT_AVAILABLE'));
      const rows = items.map(item => {
        const evidence = (item.evidence || []).map(value => `<div class="signal-desc">${escapeHtml(value)}</div>`).join('');
        const contribution = Number.isFinite(item.contribution)
          ? `<div class="signal-desc">Mức đóng góp do model cung cấp: ${item.contribution} ${escapeHtml(item.contribution_scale || '')}</div>` : '';
        return `<div class="xai-factor"><div class="xai-factor-name">${escapeHtml(item.name)} <span style="color:var(--text-muted);font-size:9px">[${escapeHtml(source)}]</span></div>${evidence}${contribution}</div>`;
      }).join('');
      return `<div class="detail-section"><div class="detail-section-title">${escapeHtml(title)} · ${status}${bundle.method ? ` · ${escapeHtml(bundle.method)}` : ''}</div>${rows || `<div class="empty-detail-desc">${escapeHtml(bundle.message || 'Model chưa trả về bằng chứng giải thích khả dụng.')}</div>`}${(bundle.limitations || []).map(value => `<div class="empty-detail-desc">${escapeHtml(value)}</div>`).join('')}</div>`;
    };
    const fusionSummary = fusionResult.overall_assessment?.summary || fusionResult.recommendation;
    const fusionItems = fusionResult.combined_indicators || [];
    const fusionPanel = fusionResult.status ? `<div class="detail-section"><div class="detail-section-title">Đánh giá tổng hợp · ${escapeHtml(getPipelineStatusLabel(fusionResult.assessment_status || fusionResult.status))}</div><div class="empty-detail-desc">${escapeHtml(fusionSummary || 'Chưa có đánh giá tổng hợp.')}</div>${fusionResult.fusion_strategy ? `<div class="signal-desc">Chiến lược: ${escapeHtml(fusionResult.fusion_strategy)} · kiểm định: ${escapeHtml(getPipelineStatusLabel(fusionResult.fusion_validation_status || 'UNKNOWN'))}</div>` : ''}${fusionResult.fusion_validation_dataset ? `<div class="signal-desc">Tập dữ liệu kiểm định: ${escapeHtml(fusionResult.fusion_validation_dataset)}</div>` : ''}${fusionResult.fusion_calibration_method ? `<div class="signal-desc">Phương pháp hiệu chuẩn: ${escapeHtml(fusionResult.fusion_calibration_method)}</div>` : ''}${(fusionResult.missing_branches || []).map(name => `<div class="signal-desc">Mô-đun không khả dụng: ${escapeHtml(name)}</div>`).join('')}${(fusionResult.explanation?.missing_information || []).map(value => `<div class="empty-detail-desc">${escapeHtml(value)}</div>`).join('')}${fusionItems.length ? `<div class="signal-desc">Có ${fusionItems.length} dấu hiệu tổng hợp trong chi tiết kết quả.</div>` : ''}</div>` : '';
    container.innerHTML = [
      bundleMarkup('Giải thích model Deepfake', deepfakeResult?.explanation, 'Model Deepfake'),
      bundleMarkup('Giải thích model Phishing', phishingResult?.model_explanation, 'Model Phishing'),
      bundleMarkup('Giải thích theo luật Phishing', phishingResult?.rule_explanation, 'Luật heuristic'),
      fusionPanel,
    ].filter(Boolean).join('') || '<div class="empty-detail-desc">Chưa có giải thích XAI hoặc kết quả tổng hợp.</div>';
  },
};

// ============================================================
// CHROME API SAFE HELPERS (Tương thích cả Extension & Preview)
// ============================================================
async function safeGetActiveTab() {
  try {
    if (typeof chrome !== 'undefined' && chrome.tabs && chrome.tabs.query) {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (tab && tab.url) return tab;
    }
  } catch (e) {
    console.warn('[AI Web] chrome.tabs not available, using fallback:', e);
  }
  return { id: null, url: '' };
}

async function safeStorageGet(key) {
  try {
    if (typeof chrome !== 'undefined' && chrome.storage && chrome.storage.local) {
      return await chrome.storage.local.get(key);
    }
  } catch (e) { }
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : {};
  } catch (e) { return {}; }
}

async function safeStorageSet(data) {
  try {
    if (typeof chrome !== 'undefined' && chrome.storage && chrome.storage.local) {
      return await chrome.storage.local.set(data);
    }
  } catch (e) { }
  try {
    for (const [k, v] of Object.entries(data)) {
      localStorage.setItem(k, JSON.stringify(v));
    }
  } catch (e) { }
}

// ============================================================
// DEEPFAKE DETAIL VIEW
// ============================================================
const MAX_SCAN_IMAGES = 10;
const MAX_VIDEO_SECONDS = 120;

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch]);
}

function formatDuration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return 'Không rõ thời lượng';
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

async function sendPageMessage(tabId, message, pageUrl = State.currentUrl) {
  if (!tabId || typeof chrome === 'undefined' || !chrome.tabs?.sendMessage) {
    throw new Error('Không thể kết nối tới tab hiện tại để lấy dữ liệu trang.');
  }
  try {
    return await chrome.tabs.sendMessage(tabId, message);
  } catch (firstError) {
    const url = String(pageUrl || '');
    if (/^(chrome|edge|about|devtools|chrome-extension|view-source):/i.test(url)) {
      throw new Error('Chrome chặn extension đọc trang hệ thống. Hãy mở một trang web HTTP/HTTPS rồi thử lại.');
    }
    if (url.startsWith('file://')) {
      throw new Error('Hãy bật “Allow access to file URLs” trong chrome://extensions cho extension này rồi thử lại.');
    }
    if (!chrome.scripting?.executeScript) {
      throw new Error('Content script chưa sẵn sàng. Hãy tải lại trang và extension rồi thử lại.');
    }
    try {
      await chrome.scripting.executeScript({ target: { tabId }, files: ['content/content_script.js'] });
      return await chrome.tabs.sendMessage(tabId, message);
    } catch (injectError) {
      throw new Error(`Không thể đọc nội dung tab. Hãy tải lại trang hoặc kiểm tra quyền truy cập của extension. ${injectError.message || firstError.message || ''}`.trim());
    }
  }
}

async function discoverMedia(sourceTab = null) {
  const tab = sourceTab || (State.scannerTabMode && State.currentTabId && chrome.tabs?.get
    ? await chrome.tabs.get(State.currentTabId) : await safeGetActiveTab());
  State.currentUrl = tab.url || State.currentUrl;
  State.currentTabId = tab.id || null;
  const response = await sendPageMessage(tab.id, { action: 'getMediaItems' }, tab.url);
  const items = Array.isArray(response?.media) ? response.media : [];
  await Promise.all(items.filter(item => item.type === 'video').map(async item => {
    try {
      const metadata = await sendPageMessage(tab.id, { action: 'getVideoMetadata', id: item.id }, tab.url);
      if (metadata?.ok) Object.assign(item, metadata);
    } catch { /* Keep the video listed with unknown duration. */ }
  }));
  return items;
}

async function collectPageScanInput(tab = null) {
  const activeTab = tab || await safeGetActiveTab();
  const payload = await sendPageMessage(activeTab.id, { action: 'getPageScanInput' }, activeTab.url);
  return payload || { url: activeTab.url || State.currentUrl, content: '', dom: {} };
}

async function persistMediaResults() {
  if (!State.currentTabId) return;
  await safeStorageSet({
    [`media_scan_v2_${State.currentTabId}`]: {
      url: State.currentUrl,
      results: Object.fromEntries(State.mediaResults),
      imageRegions: Object.fromEntries(State.imageRegions),
      ts: Date.now(),
    },
  });
}

const MEDIA_SCAN_HANDOFF_PREFIX = 'media_scan_handoff_';

async function openPersistentMediaScanner(mode, selectedIds, segment = null) {
  if (typeof chrome === 'undefined' || !chrome.tabs?.create || !chrome.storage?.session) {
    throw new Error('Trình duyệt không hỗ trợ lưu phiên quét qua popup.');
  }
  if (!State.currentTabId || !State.currentUrl) {
    throw new Error('Không xác định được trang nguồn của media đã chọn.');
  }
  const handoffId = globalThis.crypto?.randomUUID?.() || `${Date.now()}_${Math.random().toString(36).slice(2)}`;
  const key = `${MEDIA_SCAN_HANDOFF_PREFIX}${handoffId}`;
  await chrome.storage.session.set({ [key]: {
    tabId: State.currentTabId,
    url: State.currentUrl,
    mode,
    selectedIds,
    segment,
    imageRegions: mode === 'image'
      ? Object.fromEntries(selectedIds.filter(id => State.imageRegions.has(id)).map(id => [id, State.imageRegions.get(id)]))
      : {},
    createdAt: Date.now(),
  } });
  const target = chrome.runtime.getURL(`popup/popup.html?mediaScanHandoff=${encodeURIComponent(handoffId)}`);
  try {
    await chrome.tabs.create({ url: target, active: true });
  } catch (error) {
    await chrome.storage.session.remove(key);
    throw error;
  }
}

async function consumeMediaScanHandoff(handoffId) {
  if (!handoffId || !chrome?.storage?.session) return null;
  const key = `${MEDIA_SCAN_HANDOFF_PREFIX}${handoffId}`;
  const stored = await chrome.storage.session.get(key);
  await chrome.storage.session.remove(key);
  const handoff = stored[key];
  if (!handoff || Date.now() - Number(handoff.createdAt || 0) > 5 * 60 * 1000) return null;
  return handoff;
}

async function getCurrentExtensionTab() {
  const current = await chrome.tabs.getCurrent();
  if (current?.id) return current;
  const [active] = await chrome.tabs.query({ active: true, currentWindow: true });
  return active || null;
}

function setMediaMode(mode) {
  if (State.isScanning) return;
  if (mode === 'video' && State.selectedImages.size) State.selectedImages.clear();
  if (mode === 'image') State.selectedVideo = null;
  State.mediaMode = mode;
  State.mediaFilter = '';
  State.mediaNotice = '';
  renderMediaScanner();
}

function isNormalizedImageRegion(region) {
  if (!region || typeof region !== 'object') return false;
  const values = ['x', 'y', 'width', 'height'].map(key => Number(region[key]));
  if (!values.every(Number.isFinite)) return false;
  const [x, y, width, height] = values;
  return x >= 0 && y >= 0 && width > 0 && height > 0
    && x + width <= 1.000001 && y + height <= 1.000001;
}

function toggleImageSelection(id, checked) {
  if (State.isScanning) return;
  if (checked && State.selectedImages.size >= MAX_SCAN_IMAGES) {
    renderMediaScanner('Bạn chỉ có thể quét tối đa 10 ảnh trong một lần quét. Vui lòng bỏ chọn một ảnh trước khi chọn ảnh khác.');
    return;
  }
  if (checked) {
    State.selectedImages.add(id);
    State.selectedVideo = null;
    State.mediaMode = 'image';
  } else State.selectedImages.delete(id);
  renderMediaScanner();
}

function mediaResultStatus(result) {
  if (!result) return 'queued';
  if (result.status === 'MODEL_NOT_CONFIGURED') return 'model_not_configured';
  if (result.status === 'MOCK') return 'mock';
  if (result.status === 'MODEL_ERROR') return 'failed';
  if (result.status === 'NO_DATA') return 'inconclusive';
  if (result.status === 'CANCELLED') return 'cancelled';
  if (result.status === 'PROCESSING') return 'analyzing';
  if (result.status === 'PARTIAL') return 'inconclusive';
  if (result.error && result.deepfake_score == null) return /hủy|cancel/i.test(result.error) ? 'cancelled' : 'failed';
  if (result.error && Number(result.deepfake_score) === 0) return 'failed';
  if (result.face_detected === false) return 'inconclusive';
  if (result.status === 'COMPLETED' && (typeof result.deepfake_score !== 'number' || !Number.isFinite(result.deepfake_score)
      || !['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type))) return 'inconclusive';
  if (result.error) return 'inconclusive';
  return 'completed';
}

const MEDIA_STATUS_LABELS = {
  queued: 'Đang chờ', preparing: 'Đang chuẩn bị', extracting: 'Đang trích xuất frame',
  uploading: 'Đang gửi dữ liệu', analyzing: 'Đang phân tích', completed: 'Hoàn thành',
  failed: 'Thất bại', cancelled: 'Đã hủy', skipped: 'Đã bỏ qua', inconclusive: 'Chưa đủ điều kiện kết luận',
  model_not_configured: 'Chưa cấu hình model', mock: 'MOCK · chỉ kiểm thử',
};

function startMediaElapsedTimer() {
  clearInterval(State.mediaTimer);
  State.mediaStartedAt = Date.now();
  State.mediaTimer = setInterval(() => {
    const el = document.getElementById('mediaElapsed');
    if (el && State.mediaStartedAt) el.textContent = `${((Date.now() - State.mediaStartedAt) / 1000).toFixed(1)} giây`;
  }, 250);
}

function stopMediaElapsedTimer() {
  clearInterval(State.mediaTimer);
  State.mediaTimer = null;
}

function updateImageQueueProgress() {
  const ids = State.mediaQueueIds;
  const completed = ids.filter(id => State.mediaStatuses.get(id) === 'completed').length;
  const inconclusive = ids.filter(id => State.mediaStatuses.get(id) === 'inconclusive').length;
  const failed = ids.filter(id => State.mediaStatuses.get(id) === 'failed').length;
  const cancelled = ids.filter(id => State.mediaStatuses.get(id) === 'cancelled').length;
  const notConfigured = ids.filter(id => State.mediaStatuses.get(id) === 'model_not_configured').length;
  const mocked = ids.filter(id => State.mediaStatuses.get(id) === 'mock').length;
  const active = State.mediaActiveId ? 1 : 0;
  const settled = completed + inconclusive + failed + cancelled + notConfigured + mocked;
  const remaining = Math.max(0, ids.length - settled - active);
  const percent = ids.length ? Math.round((settled / ids.length) * 100) : 0;
  const current = State.mediaActiveId ? State.mediaItems.find(item => item.id === State.mediaActiveId) : null;
  State.mediaProgress = `Đang quét ảnh: ${settled}/${ids.length} đã xử lý · ${completed} hoàn thành · ${inconclusive} chưa kết luận · ${notConfigured} chưa cấu hình model · ${mocked} giả lập · ${current ? `đang xử lý ${current.alt || current.id}` : 'không có ảnh đang xử lý'} · còn ${remaining} · lỗi ${failed} · ${percent}%${State.mediaStageDetail ? ` · ${State.mediaStageDetail}` : ''}`;
}

let activeImageCrop = null;
let imageCropLoadToken = 0;

function closeImageRegionDialog() {
  imageCropLoadToken += 1;
  const dialog = document.getElementById('imageRegionDialog');
  const image = document.getElementById('imageRegionSource');
  const crop = activeImageCrop;
  activeImageCrop = null;
  if (crop?.bitmap && typeof crop.bitmap.close === 'function') crop.bitmap.close();
  if (crop?.objectUrl) URL.revokeObjectURL(crop.objectUrl);
  if (image) image.removeAttribute('src');
  if (dialog) dialog.hidden = true;
}

function drawImageRegionBox(selection) {
  const box = document.getElementById('imageRegionSelection');
  const stage = document.getElementById('imageRegionStage');
  if (!box || !stage || !selection) {
    if (box) box.hidden = true;
    return;
  }
  const bounds = stage.getBoundingClientRect();
  box.style.left = `${selection.x * bounds.width}px`;
  box.style.top = `${selection.y * bounds.height}px`;
  box.style.width = `${selection.width * bounds.width}px`;
  box.style.height = `${selection.height * bounds.height}px`;
  box.hidden = false;
  const image = document.getElementById('imageRegionSource');
  document.getElementById('imageRegionHint').textContent =
    `Vùng chọn: ${Math.round(selection.width * (image?.naturalWidth || 0))} × ${Math.round(selection.height * (image?.naturalHeight || 0))} px. Kéo lại nếu muốn đổi vùng.`;
}

async function openImageRegionSelector(mediaId) {
  if (State.isScanning) return;
  const item = State.mediaItems.find(entry => entry.id === mediaId && entry.type === 'image');
  if (!item) return;
  if (!State.selectedImages.has(item.id) && State.selectedImages.size >= MAX_SCAN_IMAGES) {
    renderMediaScanner('Đã chọn đủ 10 ảnh. Bỏ chọn một ảnh trước khi chọn vùng cho ảnh khác.');
    return;
  }

  closeImageRegionDialog();
  const loadToken = imageCropLoadToken;
  const dialog = document.getElementById('imageRegionDialog');
  const image = document.getElementById('imageRegionSource');
  const hint = document.getElementById('imageRegionHint');
  const apply = document.getElementById('applyImageRegion');
  document.getElementById('imageRegionTitle').textContent = item.alt || 'Chọn vùng cần quét';
  hint.textContent = 'Đang tải ảnh…';
  apply.disabled = true;
  dialog.hidden = false;

  try {
    const response = await fetch(item.src, { credentials: 'omit', cache: 'no-store' });
    if (!response.ok) throw new Error(`Không tải được ảnh (HTTP ${response.status}).`);
    const imageBlob = await response.blob();
    const bitmap = await createImageBitmap(imageBlob);
    const objectUrl = URL.createObjectURL(imageBlob);
    if (loadToken !== imageCropLoadToken) {
      bitmap.close();
      URL.revokeObjectURL(objectUrl);
      return;
    }
    image.src = objectUrl;
    await image.decode();
    if (loadToken !== imageCropLoadToken) {
      bitmap.close();
      URL.revokeObjectURL(objectUrl);
      return;
    }
    const savedRegion = State.imageRegions.get(item.id) || State.mediaResults.get(item.id)?.selected_region;
    activeImageCrop = { item, bitmap, objectUrl,
      selection: isNormalizedImageRegion(savedRegion) ? savedRegion : null, dragStart: null };
    document.getElementById('clearImageRegion').disabled = !activeImageCrop.selection;
    hint.textContent = `Kéo chuột trên ảnh để khoanh vùng. Ảnh gốc ${bitmap.width} × ${bitmap.height} px; chỉ vùng khoanh sẽ được gửi để phân tích.`;
    if (activeImageCrop.selection) {
      drawImageRegionBox(activeImageCrop.selection);
      apply.disabled = false;
    }
    else {
      document.getElementById('imageRegionSelection').hidden = true;
      apply.disabled = true;
    }
  } catch (error) {
    if (loadToken !== imageCropLoadToken) return;
    closeImageRegionDialog();
    renderMediaScanner(`Không mở được ảnh để chọn vùng: ${error.message}`);
  }
}

function imageRegionPointerPosition(event) {
  const stage = document.getElementById('imageRegionStage');
  const bounds = stage.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(bounds.width, event.clientX - bounds.left)) / Math.max(1, bounds.width),
    y: Math.max(0, Math.min(bounds.height, event.clientY - bounds.top)) / Math.max(1, bounds.height),
  };
}

async function createCroppedMediaItem(item, region) {
  if (!isNormalizedImageRegion(region)) throw new Error('Vùng ảnh đã chọn không hợp lệ.');
  const response = await fetch(item.src, { credentials: 'omit', cache: 'no-store' });
  if (!response.ok) throw new Error(`Không tải được ảnh để cắt vùng (HTTP ${response.status}).`);
  const bitmap = await createImageBitmap(await response.blob());
  try {
    const left = Math.min(bitmap.width - 1, Math.floor(region.x * bitmap.width));
    const top = Math.min(bitmap.height - 1, Math.floor(region.y * bitmap.height));
    const cropWidth = Math.max(1, Math.min(bitmap.width - left, Math.round(region.width * bitmap.width)));
    const cropHeight = Math.max(1, Math.min(bitmap.height - top, Math.round(region.height * bitmap.height)));
    let scale = Math.min(1, 1600 / Math.max(cropWidth, cropHeight));
    let dataUrl = '';
    for (let attempt = 0; attempt < 10; attempt += 1) {
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(cropWidth * scale));
      canvas.height = Math.max(1, Math.round(cropHeight * scale));
      const context = canvas.getContext('2d');
      if (!context) throw new Error('Không khởi tạo được vùng cắt ảnh.');
      context.fillStyle = '#fff';
      context.fillRect(0, 0, canvas.width, canvas.height);
      context.drawImage(bitmap, left, top, cropWidth, cropHeight, 0, 0, canvas.width, canvas.height);
      dataUrl = canvas.toDataURL('image/jpeg', attempt < 4 ? 0.86 - attempt * 0.08 : 0.58);
      if (dataUrl.length <= 1_900_000) {
        return { ...item, analysis_data_url: dataUrl, width: canvas.width, height: canvas.height };
      }
      if (attempt >= 3) scale *= 0.8;
    }
    throw new Error('Vùng ảnh vẫn quá lớn sau khi nén. Hãy chọn vùng nhỏ hơn.');
  } finally {
    bitmap.close();
  }
}

function bindImageRegionControls() {
  const stage = document.getElementById('imageRegionStage');
  stage?.addEventListener('pointerdown', event => {
    if (!activeImageCrop || event.button !== 0) return;
    event.preventDefault();
    stage.setPointerCapture(event.pointerId);
    activeImageCrop.dragStart = imageRegionPointerPosition(event);
    activeImageCrop.selection = null;
    document.getElementById('imageRegionSelection').hidden = true;
    document.getElementById('applyImageRegion').disabled = true;
    document.getElementById('imageRegionHint').textContent = 'Đang khoanh vùng…';
  });
  stage?.addEventListener('pointermove', event => {
    if (!activeImageCrop?.dragStart) return;
    const end = imageRegionPointerPosition(event);
    const start = activeImageCrop.dragStart;
    const selection = { x: Math.min(start.x, end.x), y: Math.min(start.y, end.y),
      width: Math.abs(end.x - start.x), height: Math.abs(end.y - start.y) };
    drawImageRegionBox(selection);
  });
  const finishSelection = event => {
    if (!activeImageCrop?.dragStart) return;
    const end = imageRegionPointerPosition(event);
    const start = activeImageCrop.dragStart;
    activeImageCrop.dragStart = null;
    const selection = { x: Math.min(start.x, end.x), y: Math.min(start.y, end.y),
      width: Math.abs(end.x - start.x), height: Math.abs(end.y - start.y) };
    const bounds = stage.getBoundingClientRect();
    if (selection.width * bounds.width < 12 || selection.height * bounds.height < 12) {
      activeImageCrop.selection = null;
      drawImageRegionBox(null);
      document.getElementById('applyImageRegion').disabled = true;
      document.getElementById('imageRegionHint').textContent = 'Vùng quá nhỏ. Kéo để chọn một vùng lớn hơn.';
      return;
    }
    activeImageCrop.selection = selection;
    drawImageRegionBox(selection);
    document.getElementById('applyImageRegion').disabled = false;
  };
  stage?.addEventListener('pointerup', finishSelection);
  stage?.addEventListener('pointercancel', finishSelection);
  document.getElementById('cancelImageRegion')?.addEventListener('click', closeImageRegionDialog);
  document.getElementById('imageRegionDialog')?.addEventListener('click', event => {
    if (event.target.id === 'imageRegionDialog') closeImageRegionDialog();
  });
  document.getElementById('applyImageRegion')?.addEventListener('click', async () => {
    if (!activeImageCrop?.selection) return;
    const { item, selection } = activeImageCrop;
    if (!State.selectedImages.has(item.id) && State.selectedImages.size >= MAX_SCAN_IMAGES) {
      closeImageRegionDialog();
      renderMediaScanner('Đã chọn đủ 10 ảnh. Bỏ chọn một ảnh trước khi thêm ảnh này vào danh sách quét.');
      return;
    }
    State.imageRegions.set(item.id, selection);
    State.selectedImages.add(item.id);
    State.selectedVideo = null;
    State.mediaMode = 'image';
    State.mediaResults.delete(item.id);
    State.mediaStatuses.delete(item.id);
    await persistMediaResults();
    closeImageRegionDialog();
    renderMediaScanner('Đã thêm ảnh vào danh sách. Khi quét, chỉ vùng bạn khoanh sẽ được gửi cho model.');
  });
  document.getElementById('clearImageRegion')?.addEventListener('click', async () => {
    if (!activeImageCrop) return;
    const id = activeImageCrop.item.id;
    State.imageRegions.delete(id);
    State.mediaResults.delete(id);
    State.mediaStatuses.delete(id);
    await persistMediaResults();
    closeImageRegionDialog();
    renderMediaScanner('Đã bỏ vùng chọn; ảnh sẽ được quét toàn bộ nếu đang được chọn.');
  });
}

async function createCroppedMediaItemForScan(item) {
  const region = State.imageRegions.get(item.id);
  return region ? createCroppedMediaItem(item, region) : item;
}

function renderMediaScanner(message = '') {
  const container = document.getElementById('deepfakeDetailContent');
  const images = State.mediaItems.filter(item => item.type === 'image');
  const videos = State.mediaItems.filter(item => item.type === 'video' || item.type === 'video_embed');
  const activeItems = State.mediaMode === 'image' ? images : videos;
  const video = videos.find(item => item.id === State.selectedVideo);
  const chosenVideoDuration = video && Number.isFinite(video.duration) ? video.duration : 0;
  const videoStartValue = Number.isFinite(State.mediaSegment?.start) ? State.mediaSegment.start : 0;
  const videoEndValue = Number.isFinite(State.mediaSegment?.end) ? State.mediaSegment.end : Math.min(chosenVideoDuration, MAX_VIDEO_SECONDS);
  const failedSelectedCount = images.filter(item => State.selectedImages.has(item.id) &&
    (State.mediaStatuses.get(item.id) || mediaResultStatus(State.mediaResults.get(item.id))) === 'failed').length;
  const supportedScoreTypes = ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'];
  const itemsMarkup = activeItems.map(item => {
    const selected = State.mediaMode === 'image' ? State.selectedImages.has(item.id) : State.selectedVideo === item.id;
    const result = State.mediaResults.get(item.id);
    const imageRegion = State.imageRegions.get(item.id) || result?.selected_region;
    const itemStatus = State.mediaStatuses.get(item.id) || mediaResultStatus(result) || 'queued';
    const thumb = item.thumbnail ? `<img src="${escapeHtml(item.thumbnail)}" alt="" />` : `<span>${item.type === 'image' ? '\u25a7' : '\u25b6'}</span>`;
    const hasModelScore = result?.status === 'COMPLETED' && supportedScoreTypes.includes(result.score_type)
      && typeof result.deepfake_score === 'number' && Number.isFinite(result.deepfake_score);
    const resultSummary = !result ? '' : hasModelScore
      ? `Kết quả model: ${result.classification || 'đã hoàn tất'} · ${result.deepfake_score.toFixed(1)}/100${result.face_count > 0 ? ` · ${result.face_count} khuôn mặt` : ''}${result.confidence == null ? '' : ` · độ tin cậy ${Number(result.confidence).toFixed(1)}%`}`
      : `${MEDIA_STATUS_LABELS[itemStatus] || itemStatus}: ${result.error || 'Chưa có điểm model.'}`;
    const resultMeta = result ? [
      result.model_version,
      result.processing_time_ms != null && Number.isFinite(Number(result.processing_time_ms)) ? `${Number(result.processing_time_ms).toFixed(0)} ms` : '',
      result.explanation?.status ? `Giải thích ${getPipelineStatusLabel(result.explanation.status)}` : '',
    ].filter(Boolean).join(' · ') : '';
    const explanations = (result?.explanation?.items || []).map(entry =>
      `<small class="scanner-xai">${escapeHtml(entry.name)}${(entry.evidence || []).length ? `: ${(entry.evidence || []).map(escapeHtml).join(' | ')}` : ''}</small>`
    ).join('');
    const frames = (result?.frame_findings || []).map(frame => {
      const validFrameScore = frame.status === 'COMPLETED' && typeof frame.score === 'number' && Number.isFinite(frame.score);
      const frameEvidence = (frame.explanation?.items || []).map(entry => `<small class="scanner-xai">${escapeHtml(entry.name)}${(entry.evidence || []).length ? `: ${(entry.evidence || []).map(escapeHtml).join(' | ')}` : ''}</small>`).join('');
      const frameLabel = getPipelineStatusLabel(frame.status);
      return `<small>Khung hình ${Number(frame.timestamp_seconds).toFixed(2)} giây · ${escapeHtml(frameLabel)}${validFrameScore ? ` · ${frame.score.toFixed(1)}/100` : ''}</small>${frameEvidence}`;
    }).join('');
    const status = result ? escapeHtml(resultSummary) :
      (item.type === 'video_embed' ? 'Video nhúng chưa được hỗ trợ' : item.type === 'image' && item.loaded === false ? 'Ảnh chưa tải xong' : State.mediaActiveId === item.id ? 'Đang phân tích' : State.isScanning && State.selectedImages.has(item.id) ? 'Đang chờ lượt quét' : 'Sẵn sàng');
    const dimensions = item.type === 'image' ? `${item.width || '?'} x ${item.height || '?'}` : formatDuration(item.duration);
    const searchText = `${item.alt || ''} ${item.src || ''} ${item.id}`.toLowerCase();
    return `<div class="scanner-media-entry"><label class="scanner-media-card ${selected ? 'selected' : ''}" data-search="${escapeHtml(searchText)}">
      <input type="checkbox" data-media-id="${escapeHtml(item.id)}" ${selected ? 'checked' : ''} ${(State.isScanning || item.type === 'video_embed') ? 'disabled' : ''} />
      <span class="scanner-thumb">${thumb}</span><span class="scanner-media-copy"><strong>${escapeHtml(item.alt || item.src || item.id)}</strong><small>${escapeHtml(MEDIA_STATUS_LABELS[itemStatus] || 'Sẵn sàng')} · ${escapeHtml(dimensions)} · ${status}</small>${imageRegion ? '<small class="scanner-region-state">Đang chọn quét vùng ảnh</small>' : ''}${resultMeta ? `<small>${escapeHtml(resultMeta)}</small>` : ''}${explanations}${frames}</span>
    </label>${item.type === 'image' ? `<button type="button" class="scanner-crop-button" data-crop-media-id="${escapeHtml(item.id)}" ${State.isScanning ? 'disabled' : ''}>${imageRegion ? 'Sửa vùng' : 'Chọn vùng'}</button>` : ''}</div>`;
  }).join('');
  const completedResults = activeItems.map(item => ({ item, result: State.mediaResults.get(item.id) }))
    .filter(entry => entry.result);
  const resultPanel = completedResults.length ? `<section class="scanner-results" aria-live="polite">
    <h3>Kết quả quét · ${completedResults.length} media</h3>
    ${completedResults.map(({ item, result }) => {
      const validScore = result.status === 'COMPLETED' && supportedScoreTypes.includes(result.score_type)
        && Number.isFinite(result.deepfake_score);
      const scoreView = validScore
        ? `<strong class="scanner-result-score">${escapeHtml(result.classification || 'Model')} · ${Number(result.deepfake_score).toFixed(1)}/100</strong><small>Điểm model không phải xác suất và chưa được hiệu chuẩn.</small>`
        : `<strong class="scanner-result-state">${escapeHtml(MEDIA_STATUS_LABELS[mediaResultStatus(result)] || result.status || 'Chưa kết luận')}</strong><small>${escapeHtml(result.error || 'Không có điểm model cho media này.')}</small>`;
      const faceViews = (result.face_findings || []).map(face => {
        const faceScore = Number.isFinite(face.deepfake_score) ? `${escapeHtml(face.classification || 'Model')} · ${Number(face.deepfake_score).toFixed(1)}/100` : 'Chưa có điểm';
        const heatmap = (face.artifacts || []).find(value => typeof value === 'string' && value.startsWith('data:image/'));
        return `<div class="scanner-face-result"><strong>Mặt ${Number(face.face_index)} · ${faceScore}</strong><small>Vùng mặt: ${Array.isArray(face.face_bbox) ? face.face_bbox.map(Number).join(', ') : '—'}</small>${heatmap ? `<img src="${escapeHtml(heatmap)}" alt="Grad-CAM khuôn mặt ${Number(face.face_index)}" />` : ''}</div>`;
      }).join('');
      const xaiItems = (result.explanation?.items || []).map(entry => `<small class="scanner-xai">${escapeHtml(entry.name)}${(entry.evidence || []).length ? `: ${(entry.evidence || []).map(escapeHtml).join(' | ')}` : ''}</small>`).join('');
      const xaiState = result.status === 'MOCK' ? 'Kết quả giả lập, không phải suy luận model.'
        : result.grad_cam_available ? `Grad-CAM: ${escapeHtml(getPipelineStatusLabel(result.explanation?.status || 'AVAILABLE'))}`
          : 'Không tạo được Grad-CAM cho media này.';
      const regionNote = result.selected_region ? '<small>Điểm này được tính trên vùng ảnh bạn đã khoanh.</small>' : '';
      return `<article class="scanner-result-item"><strong>${escapeHtml(item.alt || item.src || item.id)}</strong>${scoreView}${regionNote}<small>Model: ${escapeHtml(result.model_version || 'chưa xác định')} · ${xaiState}</small>${faceViews}${xaiItems}</article>`;
    }).join('')}
  </section>` : '';
  const videoRange = State.mediaMode === 'video' && video && video.type === 'video' ? `
    <div class="scanner-range">
      <label>Thời điểm bắt đầu (giây)<input id="videoStart" type="number" min="0" max="${chosenVideoDuration}" step="1" value="${videoStartValue}" ${State.isScanning || !chosenVideoDuration ? 'disabled' : ''} /></label>
      <label>Thời điểm kết thúc (giây)<input id="videoEnd" type="number" min="0" max="${chosenVideoDuration}" step="1" value="${videoEndValue}" ${State.isScanning || !chosenVideoDuration ? 'disabled' : ''} /></label>
      <small id="videoRangeSummary"></small>
    </div>` : '';
  container.innerHTML = `<section class="scanner-panel">
    <p class="scanner-intro">Chọn ảnh hoặc nhấn “Chọn vùng” để khoanh phần cần phân tích. Nếu không khoanh, model nhận toàn ảnh. Ảnh và video chỉ được gửi sau khi bạn bắt đầu quét.</p>
    <div class="scanner-tabs"><button data-mode="image" class="${State.mediaMode === 'image' ? 'active' : ''}">Ảnh (${images.length})</button><button data-mode="video" class="${State.mediaMode === 'video' ? 'active' : ''}">Video (${videos.length})</button></div>
    <input class="scanner-filter" id="mediaFilter" type="search" placeholder="Lọc theo tên hoặc URL" value="${escapeHtml(State.mediaFilter)}" ${State.isScanning ? 'disabled' : ''} />
    ${State.mediaMode === 'image' ? `<div class="scanner-toolbar"><strong>Đã chọn ${State.selectedImages.size}/10 ảnh</strong><button id="selectAllImages" ${State.isScanning ? 'disabled' : ''}>Chọn ảnh đủ điều kiện</button><button id="clearImages" ${State.isScanning ? 'disabled' : ''}>Bỏ chọn</button></div>` : `<div class="scanner-toolbar"><strong>Đã chọn ${video ? '1 video' : '0/1 video'} · tối đa 120 giây</strong></div>`}
    ${resultPanel}
    <div class="scanner-list">${itemsMarkup || '<p class="scanner-empty">Không tìm thấy ảnh đủ điều kiện trên trang. Ảnh nền CSS, nội dung canvas và ảnh trong iframe có thể không xuất hiện.</p>'}</div>
    ${videoRange}
    <div class="scanner-notice" id="mediaLimitMessage">${escapeHtml(message || State.mediaNotice || (State.mediaMode === 'video' ? (video && !chosenVideoDuration ? 'Chưa đọc được thời lượng hoặc video chưa sẵn sàng. Hãy tải video trên trang rồi thử lại.' : 'Video nhúng, video DRM và nguồn không cho chụp hình sẽ không thể phân tích.') : ''))}</div>
    <div class="scanner-progress" id="mediaProgress">${State.isScanning ? escapeHtml(State.mediaProgress || 'Đang xử lý') : ''}</div>
    ${State.isScanning ? '<div class="scanner-elapsed" id="mediaElapsed"></div>' : ''}
    <div class="scanner-actions">${State.isScanning ? '<button class="scanner-cancel" id="cancelMediaScan">Hủy quét</button>' : `<button class="scanner-start" id="startMediaScan" ${State.mediaMode === 'image' ? (!State.selectedImages.size ? 'disabled' : '') : (!video || !chosenVideoDuration ? 'disabled' : '')}>${State.mediaMode === 'image' ? 'Quét ảnh đã chọn' : 'Quét video đã chọn'}</button>${State.mediaMode === 'image' && failedSelectedCount ? `<button class="scanner-retry" id="retryFailedImages">Quét lại ${failedSelectedCount} ảnh lỗi</button>` : ''}${State.mediaMode === 'video' && video && (State.mediaStatuses.get(video.id) || mediaResultStatus(State.mediaResults.get(video.id))) === 'failed' ? '<button class="scanner-retry" id="retryVideoScan">Quét lại video</button>' : ''}`}</div>
  </section>`;
  container.querySelectorAll('[data-mode]').forEach(button => button.addEventListener('click', () => setMediaMode(button.dataset.mode)));
  document.getElementById('mediaFilter')?.addEventListener('input', event => {
    State.mediaFilter = event.target.value.toLowerCase().trim();
    container.querySelectorAll('.scanner-media-entry').forEach(entry => {
      const card = entry.querySelector('.scanner-media-card');
      entry.hidden = !card?.dataset.search.includes(State.mediaFilter);
    });
  });
  container.querySelectorAll('[data-media-id]').forEach(input => input.addEventListener('change', () => {
    const item = activeItems.find(entry => entry.id === input.dataset.mediaId);
    if (State.mediaMode === 'image') toggleImageSelection(input.dataset.mediaId, input.checked);
    else if (item?.type === 'video') {
      State.selectedImages.clear();
      State.selectedVideo = input.checked ? input.dataset.mediaId : null;
      renderMediaScanner();
    }
  }));
  container.querySelectorAll('[data-crop-media-id]').forEach(button => button.addEventListener('click', event => {
    event.preventDefault();
    event.stopPropagation();
    openImageRegionSelector(button.dataset.cropMediaId);
  }));
  document.getElementById('selectAllImages')?.addEventListener('click', () => {
    State.selectedVideo = null;
    const query = State.mediaFilter.toLowerCase().trim();
    const matchingImages = images.filter(item => `${item.alt || ''} ${item.src || ''} ${item.id}`.toLowerCase().includes(query));
    const remainingSlots = MAX_SCAN_IMAGES - State.selectedImages.size;
    const unselectedMatches = matchingImages.filter(item => !State.selectedImages.has(item.id));
    unselectedMatches.slice(0, remainingSlots).forEach(item => State.selectedImages.add(item.id));
    const overflow = unselectedMatches.length > remainingSlots || matchingImages.filter(item => State.selectedImages.has(item.id)).length < matchingImages.length;
    renderMediaScanner(overflow ? `Đã chọn ${State.selectedImages.size}/10 ảnh. Một số ảnh đang lọc chưa được chọn vì giới hạn; ảnh đã chọn trước đó được giữ nguyên.` : '');
  });
  document.getElementById('clearImages')?.addEventListener('click', () => { State.selectedImages.clear(); renderMediaScanner(); });
  document.getElementById('startMediaScan')?.addEventListener('click', scanSelectedImages);
  document.getElementById('startMediaScan')?.addEventListener('click', () => {
    if (State.mediaMode === 'video') scanSelectedVideo();
  });
  document.getElementById('retryFailedImages')?.addEventListener('click', () => scanSelectedImages({ retryFailedOnly: true }));
  document.getElementById('retryVideoScan')?.addEventListener('click', scanSelectedVideo);
  document.getElementById('cancelMediaScan')?.addEventListener('click', () => State.mediaAbortController?.abort());
  if (State.isScanning) {
    const elapsed = document.getElementById('mediaElapsed');
    if (elapsed && State.mediaStartedAt) elapsed.textContent = `${((Date.now() - State.mediaStartedAt) / 1000).toFixed(1)} giây`;
  }
  if (video) {
    const updateRange = () => {
      const start = Number(document.getElementById('videoStart').value);
      const end = Number(document.getElementById('videoEnd').value);
      const valid = Number.isFinite(start) && Number.isFinite(end) && start >= 0 && end <= chosenVideoDuration && end > start && end - start <= MAX_VIDEO_SECONDS;
      document.getElementById('videoRangeSummary').textContent = `Đoạn chọn: ${formatDuration(start)} – ${formatDuration(end)} (${Math.max(0, end - start)} giây)${valid ? '' : ' · Đoạn phải dài tối đa 120 giây và nằm trong video.'}`;
      const scanButton = document.getElementById('startMediaScan');
      if (scanButton && State.mediaMode === 'video') scanButton.disabled = !valid;
    };
    document.getElementById('videoStart')?.addEventListener('input', updateRange);
    document.getElementById('videoEnd')?.addEventListener('input', updateRange);
    updateRange();
  }
}

async function scanSelectedImages({ retryFailedOnly = false } = {}) {
  if (State.isScanning || State.mediaMode !== 'image' || State.selectedImages.size > MAX_SCAN_IMAGES || !State.selectedImages.size) return;
  const queue = State.mediaItems.filter(item => State.selectedImages.has(item.id) &&
    (!retryFailedOnly || (State.mediaStatuses.get(item.id) || mediaResultStatus(State.mediaResults.get(item.id))) === 'failed'));
  if (!queue.length) {
    renderMediaScanner('Không có ảnh lỗi trong lựa chọn để quét lại.');
    return;
  }
  if (!State.scannerTabMode) {
    try {
      await openPersistentMediaScanner('image', queue.map(item => item.id));
    } catch (error) {
      renderMediaScanner(`Không thể mở màn hình quét bền vững: ${error.message}`);
    }
    return;
  }
  const hasCroppedImages = queue.some(item => State.imageRegions.has(item.id));
  const mediaDescription = hasCroppedImages
    ? 'các ảnh bạn chọn; với ảnh đã khoanh, chỉ phần trong khung'
    : 'các ảnh bạn chọn';
  if (!confirmRemoteMediaSubmission(mediaDescription)) {
    renderMediaScanner('Đã hủy gửi ảnh tới API từ xa.');
    return;
  }
  State.isScanning = true;
  State.mediaAbortController = new AbortController();
  State.mediaSessionId = null;
  State.mediaNotice = '';
  State.mediaQueueIds = queue.map(item => item.id);
  State.mediaStageDetail = '';
  State.mediaActiveId = null;
  State.mediaProgress = 'Đang mở phiên quét trên backend';
  renderMediaScanner();
  try {
    State.mediaSessionId = await ApiService.startMediaSession('image', State.mediaAbortController.signal);
    queue.forEach(item => {
      State.mediaStatuses.set(item.id, 'queued');
      State.mediaResults.delete(item.id);
    });
    startMediaElapsedTimer();
    updateImageQueueProgress();
    await persistMediaResults();
    renderMediaScanner();
    for (const item of queue) {
      if (State.mediaAbortController.signal.aborted) break;
      State.mediaActiveId = item.id;
      State.mediaStatuses.set(item.id, 'preparing');
      updateImageQueueProgress();
      renderMediaScanner();
      let completedItem = false;
      for (let attempt = 0; attempt < 2 && !completedItem; attempt += 1) {
        try {
          State.mediaStatuses.set(item.id, 'analyzing');
          State.mediaStageDetail = `đang gửi ảnh ${State.mediaQueueIds.indexOf(item.id) + 1}/${queue.length}${attempt ? ' · thử lại lần cuối' : ''}`;
          updateImageQueueProgress();
          renderMediaScanner();
          const selectedRegion = State.imageRegions.get(item.id);
          const mediaToAnalyze = await createCroppedMediaItemForScan(item);
          const response = await ApiService.analyzeDeepfake(State.currentUrl, [mediaToAnalyze], State.mediaAbortController.signal, State.mediaSessionId);
          const result = response.items?.find(entry => entry.id === item.id) || { id: item.id, src: item.src, type: item.type, error: 'Backend không trả kết quả cho media này.' };
          result.src = item.src;
          if (selectedRegion) result.selected_region = selectedRegion;
          result.processing_time_ms = response.processing_time_ms ?? result.processing_time_ms;
          State.mediaResults.set(item.id, result);
          State.mediaStatuses.set(item.id, mediaResultStatus(result));
          completedItem = true;
          await persistMediaResults();
        } catch (error) {
          if (error.name === 'AbortError') {
            State.mediaStatuses.set(item.id, 'cancelled');
            State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: 'Đã hủy' });
            await persistMediaResults();
            completedItem = true;
          } else if (attempt === 0 && isRetryableScanError(error)) {
            State.mediaStageDetail = `lỗi tạm thời ở ảnh ${State.mediaQueueIds.indexOf(item.id) + 1}/${queue.length} · sẽ thử lại 1 lần`;
            updateImageQueueProgress();
            renderMediaScanner();
            continue;
          } else {
            State.mediaStatuses.set(item.id, 'failed');
            State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: error.message });
            await persistMediaResults();
            completedItem = true;
          }
        }
      }
      State.mediaActiveId = null;
      State.mediaStageDetail = '';
      updateImageQueueProgress();
      renderMediaScanner();
      if (State.mediaAbortController.signal.aborted) break;
    }
    if (State.mediaAbortController.signal.aborted) {
      for (const item of queue) {
        if (!['completed', 'failed', 'inconclusive', 'cancelled'].includes(State.mediaStatuses.get(item.id))) {
          State.mediaStatuses.set(item.id, 'cancelled');
          State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: 'Đã hủy' });
        }
      }
      updateImageQueueProgress();
      await persistMediaResults();
    }
  } catch (error) {
    if (!State.mediaSessionId) {
      State.mediaNotice = `Không thể bắt đầu phiên quét: ${error.message}`;
    } else {
      for (const item of queue) {
        if (!['completed', 'failed', 'inconclusive', 'cancelled'].includes(State.mediaStatuses.get(item.id))) {
          State.mediaStatuses.set(item.id, error.name === 'AbortError' ? 'cancelled' : 'failed');
          State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: error.name === 'AbortError' ? 'Đã hủy' : error.message });
        }
      }
      await persistMediaResults();
    }
  } finally {
    await ApiService.finishMediaSession(State.mediaSessionId);
    State.mediaSessionId = null;
    State.isScanning = false;
    State.mediaActiveId = null;
    State.mediaAbortController = null;
    State.mediaStageDetail = '';
    stopMediaElapsedTimer();
    renderMediaScanner();
  }
}

function dataUrlFromBlob(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error('Không thể đọc frame video.'));
    reader.readAsDataURL(blob);
  });
}

async function captureVisibleVideoFrame(tab, video, timestamp, segmentStart, segmentEnd) {
  const position = await sendPageMessage(tab.id, {
    action: 'seekVideoForCapture', id: video.id, timestamp, segmentStart, segmentEnd,
  }, tab.url);
  if (!position?.ok) throw new Error(position?.error || 'Không thể tua video đến frame đã chọn.');
  const screenshot = await chrome.tabs.captureVisibleTab(tab.windowId, { format: 'jpeg', quality: 90 });
  const bitmap = await createImageBitmap(await (await fetch(screenshot)).blob());
  try {
    const { x, y, width, height } = position.rect;
    const sx = bitmap.width / position.viewportWidth;
    const sy = bitmap.height / position.viewportHeight;
    const left = Math.max(0, x);
    const top = Math.max(0, y);
    const right = Math.min(position.viewportWidth, x + width);
    const bottom = Math.min(position.viewportHeight, y + height);
    if (right <= left || bottom <= top) throw new Error('Video nằm ngoài vùng hiển thị.');
    const sourceX = left * sx;
    const sourceY = top * sy;
    const sourceWidth = (right - left) * sx;
    const sourceHeight = (bottom - top) * sy;
    const scale = Math.min(1, 1280 / sourceWidth, 720 / sourceHeight);
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(sourceWidth * scale));
    canvas.height = Math.max(1, Math.round(sourceHeight * scale));
    const context = canvas.getContext('2d');
    context.drawImage(bitmap, sourceX, sourceY, sourceWidth, sourceHeight, 0, 0, canvas.width, canvas.height);
    const imageData = context.getImageData(0, 0, canvas.width, canvas.height);
    const filter = await YuNetClientFilter.hasFace(imageData);
    if (!filter.found) {
      return { timestamp_seconds: position.timestampSeconds, client_face_found: false, client_filter_ms: filter.elapsedMs };
    }
    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.82));
    if (!blob) throw new Error('Không mã hóa được frame video.');
    return { data_url: await dataUrlFromBlob(blob), timestamp_seconds: position.timestampSeconds,
      client_face_found: true, client_filter_ms: filter.elapsedMs };
  } finally {
    bitmap.close();
  }
}

async function scanSelectedVideo() {
  const video = State.mediaItems.find(item => item.id === State.selectedVideo && item.type === 'video');
  if (State.isScanning || !video || !Number.isFinite(video.duration) || video.duration <= 0) return;
  const start = Number(document.getElementById('videoStart')?.value);
  const end = Number(document.getElementById('videoEnd')?.value);
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start || end > video.duration || end - start > MAX_VIDEO_SECONDS) {
    renderMediaScanner('Đoạn video phải nằm trong thời lượng video và không vượt quá 120 giây.');
    return;
  }
  if (!State.scannerTabMode) {
    try {
      await openPersistentMediaScanner('video', [video.id], { start, end });
    } catch (error) {
      renderMediaScanner(`Không thể mở màn hình quét bền vững: ${error.message}`);
    }
    return;
  }
  const tab = State.currentTabId && chrome.tabs?.get
    ? await chrome.tabs.get(State.currentTabId) : await safeGetActiveTab();
  if (!tab.id || typeof chrome === 'undefined' || !chrome.tabs?.captureVisibleTab) {
    renderMediaScanner('Trình duyệt không cho phép chụp frame từ tab hiện tại.');
    return;
  }
  if (!confirmRemoteMediaSubmission('các frame khuôn mặt được giữ lại')) {
    renderMediaScanner('Đã hủy gửi frame tới API từ xa.');
    return;
  }
  const scannerTabId = State.scannerTabId;
  if (scannerTabId && chrome.tabs?.update) await chrome.tabs.update(tab.id, { active: true });
  const frameCount = 10;
  State.isScanning = true;
  State.mediaAbortController = new AbortController();
  State.mediaSessionId = null;
  State.mediaNotice = '';
  State.mediaQueueIds = [video.id];
  State.mediaSegment = { start, end };
  startMediaElapsedTimer();
  State.mediaProgress = 'Đang mở phiên quét trên backend';
  renderMediaScanner();
  try {
    State.mediaSessionId = await ApiService.startMediaSession('video', State.mediaAbortController.signal);
    State.mediaStatuses.set(video.id, 'preparing');
    State.mediaResults.delete(video.id);
    await persistMediaResults();
    State.mediaProgress = `Đang chuẩn bị video · đoạn ${formatDuration(start)}–${formatDuration(end)}`;
    renderMediaScanner();
    const frames = [];
    const filterTimes = [];
    let rejectedFrames = 0;
    for (let index = 0; index < frameCount; index += 1) {
      if (State.mediaAbortController.signal.aborted) break;
      const timestamp = start + (end - start) * ((index + 0.5) / frameCount);
      State.mediaStatuses.set(video.id, 'extracting');
      State.mediaProgress = `Đang sàng lọc frame ${index + 1}/${frameCount} ở trình duyệt · có mặt ${frames.length} · bỏ qua ${rejectedFrames} · đoạn ${formatDuration(start)}–${formatDuration(end)}`;
      renderMediaScanner();
      const frame = await captureVisibleVideoFrame(tab, video, timestamp, start, end);
      if (Number.isFinite(frame.client_filter_ms)) filterTimes.push(frame.client_filter_ms);
      if (frame.client_face_found && frame.data_url) frames.push({ data_url: frame.data_url, timestamp_seconds: frame.timestamp_seconds });
      else rejectedFrames += 1;
      await new Promise(resolve => setTimeout(resolve, 550));
    }
    if (State.mediaAbortController.signal.aborted) {
      State.mediaStatuses.set(video.id, 'cancelled');
      State.mediaResults.set(video.id, { id: video.id, src: video.src, type: 'video', error: 'Đã hủy quét.' });
      await persistMediaResults();
      return;
    }
    const sortedFilterTimes = [...filterTimes].sort((a, b) => a - b);
    const clientFilterStats = {
      model: 'YuNet 2026may · ONNX Runtime Web WASM',
      runtime_initialization_ms: YuNetClientFilter.initializationMs === null
        ? null : Number(YuNetClientFilter.initializationMs.toFixed(2)),
      sampled_frames: filterTimes.length,
      candidate_frames: frames.length,
      rejected_frames: rejectedFrames,
      mean_ms_per_frame: filterTimes.length ? Number((filterTimes.reduce((sum, value) => sum + value, 0) / filterTimes.length).toFixed(2)) : null,
      p95_ms_per_frame: sortedFilterTimes.length ? Number(sortedFilterTimes[Math.min(sortedFilterTimes.length - 1, Math.ceil(sortedFilterTimes.length * 0.95) - 1)].toFixed(2)) : null,
    };
    if (frames.length < 3) {
      State.mediaStatuses.set(video.id, 'inconclusive');
      State.mediaResults.set(video.id, { id: video.id, src: video.src, type: 'video', status: 'NO_DATA',
        error: `YuNet chỉ giữ lại ${frames.length}/10 frame có khuôn mặt; cần ít nhất 3 frame để chuyển lên RetinaFace.`,
        client_filter_stats: clientFilterStats, face_detected: false });
      State.mediaNotice = `Không gửi frame lên máy chủ vì chưa đủ 3 ứng viên. Bộ lọc YuNet đã loại ${rejectedFrames} frame không có mặt.`;
      await persistMediaResults();
      return;
    }
    State.mediaStatuses.set(video.id, 'uploading');
    State.mediaProgress = `YuNet giữ ${frames.length}/${frameCount} frame · đang gửi ứng viên cho RetinaFace phía máy chủ · đoạn ${formatDuration(start)}–${formatDuration(end)}`;
    renderMediaScanner();
    const payload = {
      id: video.id,
      src: video.src,
      session_id: State.mediaSessionId,
      duration_seconds: video.duration,
      segment_start_seconds: start,
      segment_end_seconds: end,
      frames,
      client_filter_stats: clientFilterStats,
    };
    let response;
    for (let attempt = 0; attempt < 2; attempt += 1) {
      try {
        response = await ApiService.analyzeVideo(State.currentUrl, payload, State.mediaAbortController.signal);
        break;
      } catch (error) {
        if (attempt === 0 && isRetryableScanError(error)) {
          State.mediaProgress = 'Lỗi mạng tạm thời · đang thử gửi lại 1 lần';
          renderMediaScanner();
          continue;
        }
        throw error;
      }
    }
    State.mediaResults.set(video.id, response.items?.[0] || { id: video.id, src: video.src, type: 'video', error: 'Backend không trả kết quả video.' });
    State.mediaStatuses.set(video.id, mediaResultStatus(State.mediaResults.get(video.id)));
    await persistMediaResults();
  } catch (error) {
    if (!State.mediaSessionId) {
      State.mediaNotice = `Không thể bắt đầu phiên video: ${error.message}`;
    } else {
      State.mediaStatuses.set(video.id, error.name === 'AbortError' ? 'cancelled' : 'failed');
      State.mediaResults.set(video.id, { id: video.id, src: video.src, type: 'video', error: error.name === 'AbortError' ? 'Đã hủy quét.' : error.message });
      await persistMediaResults();
    }
  } finally {
    try { await sendPageMessage(tab.id, { action: 'restoreVideoAfterCapture', id: video.id }, tab.url); } catch { }
    await ApiService.finishMediaSession(State.mediaSessionId);
    State.mediaSessionId = null;
    State.isScanning = false;
    State.mediaActiveId = null;
    State.mediaProgress = '';
    State.mediaAbortController = null;
    State.mediaSegment = null;
    stopMediaElapsedTimer();
    if (scannerTabId && chrome.tabs?.update) {
      try { await chrome.tabs.update(scannerTabId, { active: true }); } catch { }
    }
    renderMediaScanner();
  }
}

async function restoreMediaScanHandoff(handoffId) {
  const handoff = await consumeMediaScanHandoff(handoffId);
  if (!handoff || !Number.isInteger(handoff.tabId) || !/^https?:\/\//i.test(handoff.url || '')) {
    throw new Error('Phiên chuyển sang màn hình quét đã hết hạn. Hãy chọn media và bắt đầu lại.');
  }
  const sourceTab = await chrome.tabs.get(handoff.tabId);
  if (!sourceTab?.url || sourceTab.url !== handoff.url) {
    throw new Error('Trang nguồn đã thay đổi. Hãy mở lại media scanner trên trang cần quét.');
  }
  State.scannerTabMode = true;
  const scannerTab = await getCurrentExtensionTab();
  State.scannerTabId = scannerTab?.id || null;
  State.currentTabId = sourceTab.id;
  State.currentUrl = sourceTab.url;
  State.mediaMode = handoff.mode === 'video' ? 'video' : 'image';
  State.mediaSegment = handoff.segment || null;
  State.mediaItems = await discoverMedia(sourceTab);
  const currentIds = new Set(State.mediaItems.map(item => item.id));
  if (State.mediaMode === 'image') {
    State.selectedImages = new Set((handoff.selectedIds || []).filter(id => currentIds.has(id)));
    State.imageRegions = new Map(Object.entries(handoff.imageRegions || {})
      .filter(([id, region]) => currentIds.has(id) && isNormalizedImageRegion(region)));
  } else {
    State.selectedVideo = currentIds.has(handoff.selectedIds?.[0]) ? handoff.selectedIds[0] : null;
  }
  const cacheKey = `media_scan_v2_${State.currentTabId}`;
  const cached = await safeStorageGet(cacheKey);
  const scan = cached[cacheKey];
  State.mediaResults = new Map(scan?.url === State.currentUrl
    ? Object.entries(scan.results || {}).filter(([id, result]) => currentIds.has(id)
      && State.mediaItems.some(item => item.id === id && item.src === result.src)) : []);
  State.mediaStatuses = new Map([...State.mediaResults].map(([id, result]) => [id, mediaResultStatus(result)]));
  UI.setPageInfo(sourceTab);
  UI.showView('deepfakeDetailView');
  const missing = handoff.selectedIds?.length - (State.mediaMode === 'image' ? State.selectedImages.size : Number(Boolean(State.selectedVideo)));
  renderMediaScanner(missing > 0 ? `${missing} mục đã chọn không còn trên trang nguồn; các mục còn lại sẽ tiếp tục.` : '');
  return (State.mediaMode === 'image' ? State.selectedImages.size > 0 : Boolean(State.selectedVideo));
}

function renderModelPredictions(predictions) {
  if (!Array.isArray(predictions) || predictions.length === 0) return '';
  const rows = predictions.map(model => {
    const score = model.status === 'COMPLETED' && Number.isFinite(Number(model.score))
      ? `${Number(model.score).toFixed(1)}/100 · ${escapeHtml(model.classification || 'đã hoàn tất')}`
      : escapeHtml(getPipelineStatusLabel(model.status || 'NO_DATA'));
    const version = model.model_version ? ` · ${escapeHtml(model.model_version)}` : '';
    const error = model.error ? `<div class="signal-desc">${escapeHtml(model.error)}</div>` : '';
    return `<div class="signal-desc"><strong>${escapeHtml(model.model_name || 'Model')}:</strong> ${score}${version}</div>${error}`;
  }).join('');
  const note = predictions.length > 1
    ? 'Điểm trung bình ensemble chưa được hiệu chuẩn; xem các điểm riêng để so sánh.'
    : 'Điểm model chưa được hiệu chuẩn.';
  return `<div class="model-predictions"><div class="signal-desc"><strong>Kết quả từng model</strong></div>${rows}<div class="signal-desc">${note}</div></div>`;
}

function renderDeepfakeDetail(result) {
  const container = document.getElementById('deepfakeDetailContent');
  if (!result || !Array.isArray(result.items) || result.items.length === 0) {
    const message = result?.error || 'Chọn ảnh hoặc video trên trang để bắt đầu phân tích.';
    container.innerHTML = `<div class="empty-detail"><div class="empty-detail-title">${escapeHtml(getPipelineStatusLabel(result?.status || 'NO_DATA'))}</div><div class="empty-detail-desc">${escapeHtml(message)}</div><button class="empty-detail-btn" id="emptyScanDfBtn">Mở Media Scanner</button></div>`;
    const btn = document.getElementById('emptyScanDfBtn');
    if (btn) btn.addEventListener('click', () => document.getElementById('deepfakeDetailBtn')?.click());
    return;
  }

  const scoreFor = (status, scoreType, value) => status === 'COMPLETED'
    && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(scoreType)
    && Number.isFinite(value) ? value : null;
  const overallScore = scoreFor(result.status, result.score_type, result.overall_score);
  const explanation = result.explanation || {};
  const explanationRows = (explanation.items || []).map(entry => `
    <div class="signal-item"><div class="signal-info">
      <div class="signal-name">${escapeHtml(entry.name)}</div>
      ${(entry.evidence || []).map(value => `<div class="signal-desc">${escapeHtml(value)}</div>`).join('')}
      ${Number.isFinite(entry.contribution) ? `<div class="signal-desc">Model contribution: ${entry.contribution} ${escapeHtml(entry.contribution_scale || '')}</div>` : ''}
    </div></div>`).join('');
  const mediaItems = result.items.map(item => {
    const score = scoreFor(item.status, item.score_type, item.deepfake_score);
    const icon = item.type === 'video'
      ? `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>`
      : `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>`;
    const frames = (item.frame_findings || []).map(frame => {
      const frameScore = scoreFor(frame.status, 'MODEL_SCORE_UNCALIBRATED', frame.score);
      const evidence = (frame.explanation?.items || []).map(entry => `<div class="signal-desc">${escapeHtml(entry.name)}: ${(entry.evidence || []).map(escapeHtml).join(' · ')}</div>`).join('');
      return `<div class="signal-desc">Khung hình ${Number(frame.timestamp_seconds).toFixed(2)} giây · ${escapeHtml(getPipelineStatusLabel(frame.status))}${frameScore === null ? '' : ` · ${frameScore.toFixed(1)}/100 · ${escapeHtml(frame.classification || '')}`}</div>${renderModelPredictions(frame.model_predictions)}${evidence}`;
    }).join('');
    const itemExplanations = (item.explanation?.items || []).map(entry => `<div class="signal-desc"><strong>${escapeHtml(entry.name)}</strong>${(entry.evidence || []).map(value => ` · ${escapeHtml(value)}`).join('')}</div>`).join('');
    const filterStats = item.client_filter_stats;
    const filterStatsView = filterStats ? `<div class="signal-desc">Sàng lọc YuNet trên thiết bị: ${filterStats.mean_ms_per_frame != null && Number.isFinite(Number(filterStats.mean_ms_per_frame)) ? `trung bình ${Number(filterStats.mean_ms_per_frame).toFixed(2)} ms/frame` : 'chưa có thời gian đo'}; p95 ${filterStats.p95_ms_per_frame != null && Number.isFinite(Number(filterStats.p95_ms_per_frame)) ? `${Number(filterStats.p95_ms_per_frame).toFixed(2)} ms/frame` : 'chưa có'}; khởi tạo runtime ${filterStats.runtime_initialization_ms != null && Number.isFinite(Number(filterStats.runtime_initialization_ms)) ? `${Number(filterStats.runtime_initialization_ms).toFixed(2)} ms` : 'chưa có'}. Số liệu này đo thời gian lọc ở client, không gồm chụp frame, truyền mạng hay RetinaFace.</div>` : '';
    const heatmap = (item.artifacts || []).find(value => typeof value === 'string' && value.startsWith('data:image/jpeg;base64,'));
    const faceBox = Array.isArray(item.face_bbox) && item.face_bbox.length === 4
      ? `<div class="signal-desc">Vùng mặt được xử lý (x₁, y₁, x₂, y₂): ${item.face_bbox.map(Number).join(', ')}</div>` : '';
    const heatmapView = heatmap ? `<div class="signal-desc">Grad-CAM trên crop mặt đã mở rộng 30%:</div><img src="${escapeHtml(heatmap)}" alt="Bản đồ Grad-CAM" style="display:block;max-width:220px;border-radius:8px;margin:6px 0 10px" />` : '';
    const scoreLabel = score === null ? getPipelineStatusLabel(item.status) : `${Array.isArray(item.model_predictions) && item.model_predictions.length > 1 ? 'ensemble trung bình ' : ''}${score.toFixed(1)}/100 · ${escapeHtml(item.classification || 'Kết quả model')}`;
    return `<div class="media-item"><div class="media-thumb">${icon}</div><div class="media-info"><div class="media-name">${escapeHtml(item.id || item.type || 'media')}</div><div class="media-type">${escapeHtml(item.type === 'video' ? 'VIDEO' : 'ẢNH')} · ${scoreLabel}${score === null || item.confidence == null ? '' : ` · độ tin cậy ${Number(item.confidence).toFixed(0)}%`}</div>${score === null ? '' : `<div class="confidence-meter"><div class="confidence-meter-fill" style="width:${score}%;background:var(--indigo)"></div></div>`}${item.error ? `<div class="signal-desc">${escapeHtml(item.error)}</div>` : ''}${filterStatsView}${faceBox}${heatmapView}${renderModelPredictions(item.model_predictions)}${frames}${itemExplanations}</div><div class="media-score">${score === null ? escapeHtml(getPipelineStatusLabel(item.status)) : score.toFixed(1)}</div></div>`;
  }).join('');
  const hasMultiModelOutput = result.items.some(item => Array.isArray(item.model_predictions) && item.model_predictions.length > 1);
  const summary = overallScore === null
    ? `<div class="empty-detail-desc">${escapeHtml(result.error || 'Lượt quét này chưa có điểm model tổng hợp.')}</div>`
    : `<div class="score-dist"><div class="score-dist-item"><div class="score-dist-val ">${overallScore.toFixed(1)}</div><div class="score-dist-label">${hasMultiModelOutput ? 'Điểm ensemble cao nhất / 100 · chưa hiệu chuẩn' : 'Điểm model cao nhất / 100 · không phải xác suất'}</div></div><div class="score-dist-item"><div class="score-dist-val">${result.flagged_count ?? '—'}/${result.media_count}</div><div class="score-dist-label">Mục bị model gắn cờ / đã gửi</div></div></div>`;

  container.innerHTML = `
    <div class="detail-section">
      <div class="detail-section-title">Tổng quan Deepfake · ${escapeHtml(getPipelineStatusLabel(result.status || 'NO_DATA'))}</div>
      ${summary}
      <div class="signal-desc">Model: ${escapeHtml(result.items[0]?.model_version || result.model_version || 'chưa có thông tin')} · Giải thích: ${escapeHtml(getPipelineStatusLabel(explanation.status || 'NOT_AVAILABLE'))}${explanation.method ? ` · ${escapeHtml(explanation.method)}` : ''}</div>
    </div>
    <div class="detail-section">
      <div class="detail-section-title">Media đã phân tích (${result.media_count ?? result.items.length})</div>
      ${mediaItems}
    </div>
    <div class="detail-section">
      <div class="detail-section-title">Giải thích model Deepfake · ${escapeHtml(getPipelineStatusLabel(explanation.status || 'NOT_AVAILABLE'))}</div>
      ${explanationRows || `<div class="empty-detail-desc">${escapeHtml(explanation.message || 'Model chưa cung cấp bằng chứng giải thích.')}</div>`}
      ${(explanation.limitations || []).map(value => `<div class="empty-detail-desc">${escapeHtml(value)}</div>`).join('')}
    </div>`;
}

// PHISHING DETAIL VIEW
// ============================================================
function renderPhishingDetail(result) {
  const container = document.getElementById('phishingDetailContent');
  if (!result) {
    container.innerHTML = `<div class="empty-detail"><div class="empty-detail-title">Chưa phân tích Phishing / Scam</div><div class="empty-detail-desc">Chạy Phishing Scan để xem URL, nội dung, metadata hành vi và trạng thái model.</div></div>`;
    return;
  }

  const status = result.status || 'MODEL_NOT_CONFIGURED';
  const modelScore = status === 'COMPLETED'
    && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)
    && Number.isFinite(result.overall_score) ? result.overall_score : null;
  const heuristic = result.heuristic_analysis;
  const url = result.url_analysis || {};
  const content = result.content_analysis || {};
  const behavior = result.behavior_analysis || {};
  const esc = value => escapeHtml(String(value ?? ''));
  const levelLabels = { LOW: 'Ít dấu hiệu theo luật', MEDIUM: 'Một số dấu hiệu theo luật', HIGH: 'Nhiều dấu hiệu theo luật', CRITICAL: 'Dấu hiệu theo luật nghiêm trọng' };
  const feedStatusLabels = {
    READY: 'đang hoạt động', NOT_CONFIGURED: 'chưa có dữ liệu cục bộ',
    STALE: 'đã cũ, tạm ngừng đối chiếu', INVALID: 'không hợp lệ, tạm ngừng đối chiếu',
  };
  const modelState = status === 'COMPLETED' && modelScore !== null
    ? `<div class="detail-section"><div class="detail-section-title">${Array.isArray(result.model_predictions) && result.model_predictions.length > 1 ? 'Ensemble model' : 'Kết quả model'}</div><div class="score-dist"><div class="score-dist-item"><div class="score-dist-val">${modelScore.toFixed(1)}</div><div class="score-dist-label">${Array.isArray(result.model_predictions) && result.model_predictions.length > 1 ? 'Điểm trung bình / 100 · chưa hiệu chuẩn' : 'Điểm model / 100 · không phải xác suất nếu chưa hiệu chuẩn'}</div></div><div class="score-dist-item"><div class="score-dist-val">${esc(result.classification || 'Kết quả model')}</div><div class="score-dist-label">Phân loại</div></div></div><div class="empty-detail-desc">Model: ${esc(result.model_version || 'chưa có thông tin phiên bản')}</div>${renderModelPredictions(result.model_predictions)}</div>`
    : status === 'MOCK'
      ? `<div class="detail-section"><div class="detail-section-title">Trạng thái model · MOCK</div><div class="empty-detail-desc">Chế độ giả lập chỉ phục vụ kiểm thử tích hợp. Kết quả này không phải dự đoán AI thật và không được đưa vào đánh giá tổng hợp.</div></div>`
      : status === 'MODEL_ERROR'
        ? `<div class="detail-section"><div class="detail-section-title">Model gặp lỗi</div><div class="empty-detail-desc">${esc(result.error || 'Bộ kết nối model trả về lỗi.')}. Chưa có điểm model.</div></div>`
      : status === 'PARTIAL'
        ? `<div class="detail-section"><div class="detail-section-title">Phân tích một phần</div><div class="empty-detail-desc">Một số dữ liệu đầu vào hoặc kết quả còn thiếu. Các dấu hiệu chỉ phản ánh dữ liệu thu thập được; chưa có kết luận cuối cùng.</div></div>`
        : `<div class="detail-section"><div class="detail-section-title">Trạng thái model · ${esc(getPipelineStatusLabel(status))}</div><div class="empty-detail-desc">Chưa có kết luận từ model. Trang không được gắn nhãn an toàn hay lừa đảo.</div></div>`;

  const heuristicSection = heuristic
    ? `<div class="detail-section"><div class="detail-section-title">Đánh giá theo luật (heuristic)</div>${Number.isFinite(Number(heuristic.score)) ? `<div class="score-dist"><div class="score-dist-item"><div class="score-dist-val">${Number(heuristic.score).toFixed(0)} / 100</div><div class="score-dist-label">Điểm theo luật · không phải xác suất</div></div><div class="score-dist-item"><div class="score-dist-val">${esc(levelLabels[heuristic.risk_level] || heuristic.risk_level || 'Chưa xác định')}</div><div class="score-dist-label">Mức tạm thời</div></div></div>` : ''}<div class="empty-detail-desc" style="margin-top:8px">${esc(heuristic.disclaimer || 'Đây là đánh giá sơ bộ từ các luật, không phải kết quả model.')}</div><div class="empty-detail-desc">Ngưỡng tạm thời: vừa ${Number(heuristic.thresholds?.medium ?? 20)}, cao ${Number(heuristic.thresholds?.high ?? 40)}, nghiêm trọng ${Number(heuristic.thresholds?.critical ?? 70)} điểm.</div><div class="empty-detail-desc">Feed URL công khai: ${esc(feedStatusLabels[heuristic.public_url_feed_status] || heuristic.public_url_feed_status || 'chưa xác định')}${heuristic.public_url_feed_entries ? ` · ${Number(heuristic.public_url_feed_entries).toLocaleString('vi-VN')} URL` : ''}${heuristic.public_url_feed_updated_at_utc ? ` · cập nhật ${esc(heuristic.public_url_feed_updated_at_utc)}` : ''}.</div><div class="empty-detail-desc">Phương pháp: ${esc(heuristic.method || 'nhóm luật có thể giải thích')}.</div><div class="empty-detail-desc">Cách tính: ${esc(heuristic.calculation || 'điểm trọng số của luật, không phải xác suất')}.</div></div>`
    : `<div class="detail-section"><div class="detail-section-title">Đánh giá theo luật</div><div class="empty-detail-desc">Backend chưa trả về đánh giá heuristic.</div></div>`;

  const indicatorRows = (result.rule_indicators || []).map(item => `
    <div class="signal-item">
      <div class="signal-icon ${item.severity === 'high' || item.severity === 'critical' ? 'signal-high' : 'signal-low'}">!</div>
      <div class="signal-info">
        <div class="signal-name">${esc(item.title)} <span style="color:var(--text-muted)">+${Number(item.points || 0)} điểm · ${esc(item.source)}</span></div>
        <div class="signal-desc">${esc(item.description)}</div>
        ${(item.evidence || []).map(e => `<div class="signal-desc">Bằng chứng: ${esc(e)}</div>`).join('')}
        ${item.recommendation ? `<div class="signal-desc">Khuyến nghị: ${esc(item.recommendation)}</div>` : ''}
      </div>
    </div>`).join('');
  const recommendations = (heuristic?.recommendations || []).map(item => `<li>${esc(item)}</li>`).join('');
  const keywordLabels = { login: 'Ngôn từ đăng nhập', account_verification: 'Xác minh tài khoản', otp: 'Mã OTP / xác thực', banking_payment: 'Ngân hàng / thanh toán', urgency_threat: 'Khẩn cấp / đe dọa', prize_reward: 'Giải thưởng / quà tặng' };
  const keywordRows = Object.entries(content.keyword_categories || {}).map(([key, item]) => {
    const matches = Array.isArray(item?.matches) ? item.matches : [];
    return `<div class="signal-desc"><strong>${esc(keywordLabels[key] || key)}:</strong> ${matches.length ? matches.map(esc).join(', ') : 'Không tìm thấy cụm từ khớp'}</div>`;
  }).join('');
  const urlRows = [
    ['Độ dài URL', `${Number(url.url_length || 0)} ký tự`], ['Độ dài tên miền', `${Number(url.domain_length || 0)} ký tự`],
    ['Tên miền phụ', `${Number(url.subdomain_count || 0)}${url.subdomains ? ` · ${esc(url.subdomains)}` : ''}`],
    ['Đường dẫn', `${Number(url.path_length || 0)} ký tự · ${Number(url.path_depth || 0)} cấp`],
    ['Tham số truy vấn', Number(url.query_parameter_count || 0)], ['Dấu chấm / gạch nối', `${Number(url.dot_count || 0)} / ${Number(url.hyphen_count || 0)}`],
    ['Tỷ lệ chữ số', `${(Number(url.digit_ratio || 0) * 100).toFixed(1)}%`], ['Tên miền dùng IP', url.is_ip_address ? 'Có' : 'Không'],
    ['HTTPS', url.has_https ? 'Có' : 'Không'], ['Dịch vụ rút gọn URL', url.is_shortener ? 'Có' : 'Không'],
    ['Unicode / punycode', url.has_unicode_or_punycode ? 'Có dấu hiệu' : 'Không phát hiện'],
  ].map(([label, value]) => `<div class="signal-desc"><strong>${esc(label)}:</strong> ${value}</div>`).join('');
  const modelExplanation = result.model_explanation || {};
  const modelEvidence = (modelExplanation.items || []).map(item => `<div class="signal-item"><div class="signal-info"><div class="signal-name">${esc(item.name)}</div>${(item.evidence || []).map(evidence => `<div class="signal-desc">${esc(evidence)}</div>`).join('')}${Number.isFinite(item.contribution) ? `<div class="signal-desc">Mức đóng góp do model cung cấp: ${item.contribution} ${esc(item.contribution_scale || '')}</div>` : ''}</div></div>`).join('');
  const modelXaiSection = `<div class="detail-section"><div class="detail-section-title">Giải thích model Phishing (XAI) · ${esc(getPipelineStatusLabel(modelExplanation.status || 'NOT_AVAILABLE'))}</div>${modelEvidence || `<div class="empty-detail-desc">${esc(modelExplanation.message || 'Model chưa cung cấp bằng chứng giải thích.')}</div>`}${(modelExplanation.limitations || []).map(value => `<div class="empty-detail-desc">${esc(value)}</div>`).join('')}</div>`;
  const ruleExplanation = result.rule_explanation || {};
  const redirectState = behavior.redirect_count == null ? 'Trình duyệt chưa ghi nhận' : `${Number(behavior.redirect_count)} lần ghi nhận`;
  const urlDisplay = url.scanned_url || (url.domain ? `${url.has_https ? 'https' : 'http'}://${url.domain}/` : 'Không có URL');

  container.innerHTML = `
    <div class="detail-section">
      <div class="detail-section-title">Phishing · ${esc(getPipelineStatusLabel(status))}</div>
      <div class="signal-desc">URL đã phân tích: ${esc(urlDisplay)}</div>
      <div class="signal-desc">Tên miền: ${esc(url.domain || 'Không có dữ liệu')} · tên miền đăng ký: ${esc(url.registered_domain || 'Không có dữ liệu')}</div>
      ${result.error ? `<div class="signal-desc">Thông tin lỗi: ${esc(result.error)}</div>` : ''}
    </div>
    ${modelState}
    ${status === 'COMPLETED' ? '' : renderModelPredictions(result.model_predictions)}
    ${heuristicSection}
    <div class="detail-section"><div class="detail-section-title">Giải thích luật · heuristic · ${esc(getPipelineStatusLabel(ruleExplanation.status || 'NOT_AVAILABLE'))}</div><div class="empty-detail-desc">Các dấu hiệu này đến từ bộ luật, được tách riêng khỏi XAI và điểm model.</div></div>
    <div class="detail-section">
      <div class="detail-section-title">Dấu hiệu theo luật (${(result.rule_indicators || []).length})</div>
      ${indicatorRows || '<div class="empty-detail-desc">Không có luật nào khớp với metadata đã thu thập. Điều này không đồng nghĩa trang đã được xác nhận an toàn.</div>'}
    </div>
    <div class="detail-section">
      <div class="detail-section-title">Phân tích URL</div>
      <div class="signal-desc">Tên miền đăng ký: ${esc(url.registered_domain || 'Chưa rõ')} · TLD: ${esc(url.tld || 'Chưa rõ')}</div>
      ${urlRows}
      <div class="signal-desc">Đối chiếu thương hiệu: ${esc(url.brand_match?.match_type || 'Không phát hiện')} ${url.brand_match?.brand ? `(${esc(url.brand_match.brand)})` : ''}</div>
      <div class="signal-desc">Chuyển hướng: ${esc(redirectState)} · khai báo meta refresh: ${Number(url.meta_refresh_count || 0)}</div>
      <div class="signal-desc">Backend không mở hoặc truy cập các địa chỉ chuyển hướng.</div>
    </div>
    <div class="detail-section">
      <div class="detail-section-title">Phân tích nội dung</div>
      <div class="signal-desc">Tiêu đề: ${esc(content.title || 'Không có dữ liệu')} · độ dài văn bản nhìn thấy: ${Number(content.text_length || 0)} ký tự</div>
      <div class="signal-desc">Biểu mẫu: ${Number(content.form_count || 0)} · biểu mẫu mật khẩu: ${Number(content.password_form_count || 0)} · liên kết ngoài: ${Number(content.external_link_count || 0)}</div>
      ${keywordRows}
      <div class="signal-desc">Tên miền ngoài được tham chiếu: ${esc((content.external_link_domains || []).join(', ') || 'Không ghi nhận')}</div>
    </div>
    <div class="detail-section">
      <div class="detail-section-title">Metadata hành vi</div>
      <div class="signal-desc">Form gửi dữ liệu ra ngoài: ${Number(behavior.external_form_count || 0)} · form mật khẩu: ${Number(behavior.password_form_count || 0)} · form có trường email/thanh toán: ${Number(behavior.sensitive_field_form_count || 0)}</div>
      <div class="signal-desc">Liên kết mở cửa sổ mới: ${Number(behavior.new_window_link_count || 0)} · script: ${Number(content.script_count || 0)} · iframe: ${Number(content.iframe_count || 0)}</div>
      <div class="signal-desc">Chuyển hướng: ${esc(redirectState)} · cửa sổ bật lên: ${behavior.popup_count == null ? 'Chưa ghi nhận' : Number(behavior.popup_count)}</div>
    </div>
    ${recommendations ? `<div class="detail-section"><div class="detail-section-title">Khuyến nghị</div><ul>${recommendations}</ul></div>` : ''}
    ${modelXaiSection}
  `;
}

// ============================================================
// SCAN FLOW
// ============================================================
function branchResponse(fusion, branchName) {
  const normalized = fusion?.[branchName]?.result;
  const response = normalized?.metadata?.response;
  if (response) return response;
  return {
    success: false, status: fusion?.[branchName]?.status || 'MODEL_ERROR',
    overall_score: null, classification: null, error: fusion?.[branchName]?.error || 'Branch response unavailable.',
    media_count: 0, flagged_count: null, items: [], signals_count: 0, signals: [],
    url_analysis: {}, xai: { factors: [] }, model_version: '',
  };
}

async function runScan() {
  if (State.isScanning) return;
  State.isScanning = true;
  const btn = document.getElementById('scanBtn');
  btn.disabled = true;
  btn.classList.add('scanning');
  btn.querySelector('span').textContent = 'Đang quét toàn diện…';
  UI.setAnalyzing();
  try {
    const tab = await safeGetActiveTab();
    State.currentUrl = tab.url || '';
    State.currentTabId = tab.id || null;
    UI.setPageInfo(tab);
    if (!/^https?:\/\//i.test(State.currentUrl)) throw new Error('Trang này không cung cấp địa chỉ HTTP hoặc HTTPS để quét.');
    const [media, pageData] = await Promise.all([discoverMedia(), collectPageScanInput(tab)]);
    const images = media.filter(item => item.type === 'image').slice(0, MAX_SCAN_IMAGES).map(({ id, src, type, width, height }) => ({ id, src, type, width, height }));
    const fusion = await ApiService.analyzeFusion(State.currentUrl, images, pageData);
    const deepfakeResult = branchResponse(fusion, 'deepfake');
    const phishingResult = branchResponse(fusion, 'phishing');
    State.results = { deepfake: deepfakeResult, phishing: phishingResult, fusion };
    UI.renderOverallResult(deepfakeResult, phishingResult, fusion);
    UI.renderDeepfakeModule(deepfakeResult);
    UI.renderPhishingModule(phishingResult);
    UI.renderXAI(deepfakeResult, phishingResult, fusion);
    renderDeepfakeDetail(deepfakeResult);
    renderPhishingDetail(phishingResult);
    const storedState = JSON.parse(JSON.stringify(State.results));
    storedState.phishing = redactPhishingResultForStorage(storedState.phishing);
    const storedBranchResponse = storedState.fusion?.phishing?.result?.metadata?.response;
    if (storedBranchResponse) {
      storedState.fusion.phishing.result.metadata.response = redactPhishingResultForStorage(storedBranchResponse);
    }
    const storedPage = buildSafePagePayload(State.currentUrl);
    await safeStorageSet({
      [`result_v2_${tab.id}`]: { ...storedState, url: storedPage.url,
        url_metrics: storedPage.dom.page_url_metrics, ts: Date.now() },
    });
  } catch (error) {
    console.error('[AI Web] Full scan failed:', error);
    const failureStatus = error.status === 422 ? 'NO_DATA' : 'MODEL_ERROR';
    const failedBranch = { status: failureStatus, overall_score: null, error: error.message, items: [], signals: [], xai: { factors: [] } };
    State.results = { deepfake: failedBranch, phishing: failedBranch, fusion: { status: failureStatus, recommendation: error.message } };
    UI.renderOverallResult(failedBranch, failedBranch, State.results.fusion);
    UI.renderDeepfakeModule(failedBranch);
    UI.renderPhishingModule(failedBranch);
  } finally {
    State.isScanning = false;
    btn.disabled = false;
    btn.classList.remove('scanning');
    btn.querySelector('span').textContent = 'Quét toàn diện';
  }
}

async function runPhishingOnly() {
  if (State.isScanning) return;
  State.isScanning = true;
  const button = document.getElementById('scanBtn');
  if (button) button.disabled = true;
  if (button) { button.classList.add('scanning'); button.querySelector('span').textContent = 'Đang phân tích website…'; }
  document.getElementById('riskBadge').textContent = 'Đang quét website';
  document.getElementById('riskStatusDot').className = 'status-dot analyzing';
  document.getElementById('riskStatusText').textContent = 'Đang phân tích URL và nội dung trang…';
  document.getElementById('phishingStatus').innerHTML = '<div class="status-dot analyzing"></div>';
  document.getElementById('phishingBody').innerHTML = '<div class="module-idle-state">Đang phân tích…</div>';
  try {
    const tab = await safeGetActiveTab();
    State.currentUrl = tab.url || '';
    State.currentTabId = tab.id || null;
    UI.setPageInfo(tab);
    if (!/^https?:\/\//i.test(State.currentUrl)) throw new Error('Trang này không cung cấp địa chỉ HTTP hoặc HTTPS để quét.');
    const pageData = await collectPageScanInput(tab);
    const result = await ApiService.analyzePhishing(State.currentUrl, pageData.content || '', (() => { const dom = { ...(pageData.dom || {}) }; delete dom.page_text; return dom; })(), pageData.html_snapshot || '');
    State.results = { ...(State.results || {}), phishing: result };
    UI.renderPhishingModule(result);
    UI.renderSingleBranchResult('phishing', result);
    renderPhishingDetail(result);
  } catch (error) {
    const failed = { status: error.status === 422 ? 'NO_DATA' : 'MODEL_ERROR', error: error.message, signals: [], items: [] };
    UI.renderPhishingModule(failed);
    UI.renderSingleBranchResult('phishing', failed);
    document.getElementById('phishingDetailContent').innerHTML = `<div class="empty-detail"><div class="empty-detail-title">Quét không thành công</div><div class="empty-detail-desc">${escapeHtml(error.message)}</div></div>`;
  } finally {
    State.isScanning = false;
    if (button) { button.disabled = false; button.classList.remove('scanning'); button.querySelector('span').textContent = 'Quét website'; }
  }
}

// ============================================================
// BACKEND HEALTH CHECK
// ============================================================
async function checkBackend() {
  const dot = document.getElementById('backendDot');
  const status = document.getElementById('backendStatus');

  try {
    const health = await ApiService.checkHealth(State.settings.apiEndpoint);
    dot.className = 'model-dot connected';
    const modules = health.modules || {};
    const describe = item => item?.loaded ? item.version : 'MODEL_NOT_CONFIGURED';
    status.textContent = `Backend · DF ${describe(modules.deepfake)} · PH ${describe(modules.phishing)}`;
  } catch {
    dot.className = 'model-dot';
    status.textContent = 'Backend: Chưa kết nối';
  }
}

// ============================================================
// SETTINGS
// ============================================================
async function loadSettings() {
  const stored = await safeStorageGet('deepguard_settings');
  if (stored.deepguard_settings) {
    Object.assign(State.settings, stored.deepguard_settings);
  }

  document.getElementById('apiEndpoint').value = State.settings.apiEndpoint;
  document.getElementById('toggleDeepfake').checked = State.settings.enableDeepfake;
  document.getElementById('togglePhishing').checked = State.settings.enablePhishing;
  document.getElementById('toggleAutoScan').checked = false;
  document.getElementById('toggleAutoScan').disabled = true;
  document.getElementById('toggleAutoScan').title = 'Media chỉ được quét sau khi bạn chủ động chọn.';
  document.getElementById('toggleXai').checked = State.settings.showXai;
  document.getElementById('riskThreshold').value = State.settings.riskThreshold;
  document.getElementById('thresholdVal').textContent = State.settings.riskThreshold;
}

async function saveSettings() {
  State.settings = {
    apiEndpoint: document.getElementById('apiEndpoint').value.trim() || CONFIG.API_BASE_URL,
    enableDeepfake: document.getElementById('toggleDeepfake').checked,
    enablePhishing: document.getElementById('togglePhishing').checked,
    autoScan: false,
    showXai: document.getElementById('toggleXai').checked,
    riskThreshold: parseInt(document.getElementById('riskThreshold').value),
  };
  await safeStorageSet({ deepguard_settings: State.settings });

  const btn = document.getElementById('saveSettingsBtn');
  btn.textContent = '✓ Đã lưu!';
  setTimeout(() => { btn.textContent = 'Lưu cài đặt'; }, 1500);
}

// ============================================================
// EVENT LISTENERS
// ============================================================
const MEDIA_SCAN_HANDOFF_ID = new URLSearchParams(window.location.search).get('mediaScanHandoff');
if (MEDIA_SCAN_HANDOFF_ID) document.documentElement.classList.add('scanner-tab');

document.addEventListener('DOMContentLoaded', async () => {
  bindImageRegionControls();
  await loadSettings();
  await checkBackend();
  let pendingPersistentScan = false;

  if (MEDIA_SCAN_HANDOFF_ID) {
    try {
      pendingPersistentScan = await restoreMediaScanHandoff(MEDIA_SCAN_HANDOFF_ID);
    } catch (error) {
      State.scannerTabMode = true;
      const scannerTab = await getCurrentExtensionTab();
      State.scannerTabId = scannerTab?.id || null;
      State.mediaItems = [];
      UI.showView('deepfakeDetailView');
      renderMediaScanner(error.message);
    }
  } else {
    // Khởi tạo tab hiện tại; scan handoff mở UI riêng trong tab extension.
    try {
      const tab = await safeGetActiveTab();
      if (tab?.url) {
        State.currentUrl = tab.url;
        State.currentTabId = tab.id || null;
        UI.setPageInfo(tab);

        // Load cache nếu có
        const cached = await safeStorageGet(`result_v2_${tab.id}`);
        const result = cached[`result_v2_${tab.id}`];
        const currentPage = /^https?:\/\//i.test(tab.url) ? buildSafePagePayload(tab.url) : null;
        const cacheUrl = currentPage?.url || tab.url;
        const sameUrlShape = currentPage && JSON.stringify(result?.url_metrics) === JSON.stringify(currentPage.dom.page_url_metrics);
        if (result && result.url === cacheUrl && sameUrlShape && (Date.now() - result.ts) < 300000) {
          State.results = result;
          UI.renderOverallResult(result.deepfake, result.phishing, result.fusion);
          UI.renderDeepfakeModule(result.deepfake);
          UI.renderPhishingModule(result.phishing);
          UI.renderXAI(result.deepfake, result.phishing, result.fusion);
          renderDeepfakeDetail(result.deepfake);
          renderPhishingDetail(result.phishing);
          document.getElementById('scanBtn').querySelector('span').textContent = 'Phân tích lại';
        }
      }
    } catch (err) {
      console.warn('[AI Web] Tab query error:', err);
    }
  }

  // Media analysis always requires explicit selection in the scanner.
  document.getElementById('scanBtn').querySelector('span').textContent = 'Quét toàn diện';

  // Mở Settings
  document.getElementById('settingsBtn').addEventListener('click', () => UI.showView('settingsView'));

  // Mở Deepfake Detail (kể cả khi chưa scan, hiển thị empty state có nút scan)
  const openDeepfakeDetail = () => {
    State.mediaNotice = '';
    discoverMedia().then(async items => {
      State.mediaItems = items;
      const cacheKey = State.currentTabId ? `media_scan_v2_${State.currentTabId}` : null;
      const cached = cacheKey ? await safeStorageGet(cacheKey) : {};
      const scan = cacheKey ? cached[cacheKey] : null;
      const cachedResults = scan?.url === State.currentUrl ? Object.entries(scan.results || {}) : [];
      State.mediaResults = new Map(cachedResults.filter(([id, result]) => items.some(item => item.id === id && item.src === result.src)));
      State.imageRegions = new Map(Object.entries(scan?.url === State.currentUrl ? scan.imageRegions || {} : {})
        .filter(([id, region]) => items.some(item => item.id === id) && isNormalizedImageRegion(region)));
      State.selectedImages.clear();
      State.selectedVideo = null;
      State.mediaMode = 'image';
      State.mediaFilter = '';
      renderMediaScanner();
    }).catch(error => {
      State.mediaItems = [];
      renderMediaScanner(`Không thể lấy danh sách media: ${error.message}`);
    });
    UI.showView('deepfakeDetailView');
  };

  const modeButtons = [...document.querySelectorAll('.scan-mode')];
  const updateScanMode = mode => {
    if (State.isScanning) return;
    State.scanMode = mode;
    for (const button of modeButtons) {
      const selected = button.dataset.mode === mode;
      button.classList.toggle('selected', selected);
      button.setAttribute('aria-pressed', String(selected));
    }
    const labels = { full: 'Quét toàn diện', phishing: 'Quét website', deepfake: 'Chọn media để quét' };
    document.getElementById('scanBtn').querySelector('span').textContent = labels[mode];
  };
  modeButtons.forEach(button => button.addEventListener('click', () => updateScanMode(button.dataset.mode)));
  document.getElementById('scanBtn').addEventListener('click', () => {
    if (State.scanMode === 'deepfake') openDeepfakeDetail();
    else if (State.scanMode === 'phishing') runPhishingOnly();
    else runScan();
  });

  document.getElementById('deepfakeDetailBtn').addEventListener('click', (e) => {
    e.stopPropagation();
    openDeepfakeDetail();
  });

  document.getElementById('deepfakeCard').addEventListener('click', (e) => {
    if (e.target.closest('.module-btn')) return;
    openDeepfakeDetail();
  });

  // Mở Phishing Detail (kể cả khi chưa scan, hiển thị empty state có nút scan)
  const openPhishingDetail = () => {
    if (!State.results) {
      renderPhishingDetail(null);
    } else {
      renderPhishingDetail(State.results.phishing);
    }
    UI.showView('phishingDetailView');
  };

  document.getElementById('phishingDetailBtn').addEventListener('click', (e) => {
    e.stopPropagation();
    openPhishingDetail();
  });

  document.getElementById('phishingCard').addEventListener('click', (e) => {
    if (e.target.closest('.module-btn')) return;
    openPhishingDetail();
  });

  // Các nút Quay lại
  document.getElementById('backFromDeepfake').addEventListener('click', () => UI.showMainView());
  document.getElementById('backFromPhishing').addEventListener('click', () => UI.showMainView());
  document.getElementById('backFromSettings').addEventListener('click', () => UI.showMainView());

  // Lưu cài đặt & Slider
  document.getElementById('saveSettingsBtn').addEventListener('click', saveSettings);
  document.getElementById('riskThreshold').addEventListener('input', (e) => {
    document.getElementById('thresholdVal').textContent = e.target.value;
  });

  // Kiểm tra kết nối backend
  document.getElementById('testConnBtn').addEventListener('click', async () => {
    const endpoint = document.getElementById('apiEndpoint').value;
    const resultEl = document.getElementById('connResult');
    resultEl.textContent = 'Đang kiểm tra...';
    resultEl.className = 'conn-result';
    try {
      await ApiService.checkHealth(endpoint);
      resultEl.textContent = '✓ Kết nối thành công';
      resultEl.className = 'conn-result success';
    } catch {
      resultEl.textContent = '✗ Không thể kết nối. Kiểm tra backend đang chạy.';
      resultEl.className = 'conn-result error';
    }
  });

  if (pendingPersistentScan) {
    window.setTimeout(() => {
      if (State.mediaMode === 'video') scanSelectedVideo();
      else scanSelectedImages();
    }, 0);
  }
});

window.addEventListener('pagehide', () => {
  if (!State.isScanning) return;
  State.mediaAbortController?.abort();
  if (State.mediaSessionId) ApiService.finishMediaSession(State.mediaSessionId);
  if (State.selectedVideo && State.currentTabId && typeof chrome !== 'undefined') {
    chrome.tabs?.sendMessage?.(State.currentTabId, { action: 'restoreVideoAfterCapture', id: State.selectedVideo }).catch(() => {});
  }
});

