const { postAnalyze } = require("../../utils/api");
const { prepareImageUpload } = require("../../utils/image");

function formatScore(value) {
  if (value === undefined || value === null || Number.isNaN(Number(value))) {
    return "--";
  }
  return Number(value).toFixed(4);
}

function decorateAnalysis(result) {
  const probabilityMap = result.probability_map || {};
  const modelProbabilityMap = result.model_probability_map || {};
  const predictedLabel = result.predicted_label || "cover";
  let resultSummary = "这张图没有经过隐写";
  if (predictedLabel === "lsb") {
    resultSummary = "检测到 LSB 隐写";
  } else if (predictedLabel === "dct") {
    resultSummary = "检测到 DCT 隐写";
  }
  return {
    ...result,
    result_summary: resultSummary,
    confidence_text: formatScore(result.confidence),
    presence_score_text: formatScore(result.presence_score),
    family_score_text: formatScore(result.family_score),
    algorithm_confidence_text: formatScore(result.algorithm_confidence),
    joint_confidence_text: formatScore(result.joint_confidence),
    rs_lsb_score_text: formatScore(result.rs_lsb_score),
    chi_square_lsb_score_text: formatScore(result.chi_square_lsb_score),
    traditional_lsb_support_text: formatScore(result.traditional_lsb_support),
    validated_algorithm_text: result.validated_algorithm || "--",
    validation_source_text: result.validation_source || "--",
    probability_rows: [
      { label: "cover", value: formatScore(probabilityMap.cover) },
      { label: "lsb", value: formatScore(probabilityMap.lsb) },
      { label: "dct", value: formatScore(probabilityMap.dct) },
    ],
    model_probability_rows: [
      { label: "cover", value: formatScore(modelProbabilityMap.cover) },
      { label: "lsb", value: formatScore(modelProbabilityMap.lsb) },
      { label: "dct", value: formatScore(modelProbabilityMap.dct) },
    ],
  };
}

function normalizeAnalyzeErrorMessage(error) {
  const message = (error && error.message) || "";
  if (message.includes("Client network socket disconnected before secure TLS connection was established")) {
    return "云存储上传暂时不可用，系统会改为内联传输。请重新点击一次“开始分析”。";
  }
  if (message.includes("Failed to call cloud container")) {
    return "云托管调用失败，系统已自动重试；如果仍失败，请稍后再试或换一张更小的 PNG 图片。";
  }
  return message || "分析失败。";
}

function showUploadFallbackNotice(upload) {
  if (!upload || !upload.uploadWarning) {
    return;
  }
  wx.showToast({
    title: "已切换内联传输",
    icon: "none",
    duration: 2200,
  });
}

Page({
  data: {
    busy: false,
    imageLocalPath: "",
    filename: "",
    tempUrl: "",
    imageBase64: "",
    result: null,
    errorMessage: "",
  },

  onShow() {
    this.syncSharedUpload();
  },

  syncSharedUpload() {
    const upload = getApp().globalData.currentUpload;
    if (!upload) {
      return;
    }
    this.setData({
      imageLocalPath: upload.localPath || "",
      filename: upload.filename || "",
      tempUrl: upload.tempUrl || "",
      imageBase64: upload.imageBase64 || "",
    });
  },

  goPage(event) {
    const path = event.currentTarget.dataset.path;
    if (!path || path === `/${this.route}`) {
      return;
    }
    wx.redirectTo({ url: path });
  },

  async handleSelectImage() {
    this.setData({ busy: true, errorMessage: "", result: null });
    try {
      const upload = await prepareImageUpload();
      getApp().setCurrentUpload(upload);
      showUploadFallbackNotice(upload);
      this.setData({
        busy: false,
        imageLocalPath: upload.localPath,
        filename: upload.filename,
        tempUrl: upload.tempUrl,
        imageBase64: upload.imageBase64 || "",
      });
    } catch (error) {
      this.setData({
        busy: false,
        errorMessage: normalizeAnalyzeErrorMessage(error),
      });
    }
  },

  async handleAnalyze() {
    let { tempUrl, filename, imageLocalPath, imageBase64 } = this.data;
    this.setData({ busy: true, errorMessage: "" });
    try {
      if (!tempUrl && !imageBase64) {
        const upload = await prepareImageUpload();
        getApp().setCurrentUpload(upload);
        showUploadFallbackNotice(upload);
        tempUrl = upload.tempUrl || "";
        filename = upload.filename;
        imageLocalPath = upload.localPath;
        imageBase64 = upload.imageBase64 || "";
      }

      const result = await postAnalyze({
        temp_url: tempUrl,
        image_base64: imageBase64,
        filename,
      });

      this.setData({
        busy: false,
        imageLocalPath,
        filename,
        tempUrl,
        imageBase64,
        result: decorateAnalysis(result),
      });
    } catch (error) {
      this.setData({
        busy: false,
        errorMessage: normalizeAnalyzeErrorMessage(error),
      });
    }
  },
});
