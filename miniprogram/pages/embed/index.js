const { postEmbed } = require("../../utils/api");
const { prepareImageUpload, saveImageToAlbum, writeBase64Image } = require("../../utils/image");

function formatScore(value) {
  if (value === undefined || value === null || Number.isNaN(Number(value))) {
    return "--";
  }
  return Number(value).toFixed(4);
}

function decorateEmbedding(result) {
  return {
    ...result,
    payload_bytes_text: String(result.payload_bytes),
    stored_payload_bytes_text: String(result.stored_payload_bytes),
    capacity_bytes_text: String(result.capacity_bytes),
    message_capacity_bytes_text: String(result.message_capacity_bytes),
    psnr_text: formatScore(result.psnr),
    ssim_text: formatScore(result.ssim),
    quantization_step_text:
      result.quantization_step === undefined || result.quantization_step === null
        ? "--"
        : String(result.quantization_step),
    repetition_text:
      result.repetition === undefined || result.repetition === null
        ? "--"
        : String(result.repetition),
  };
}

function normalizeEmbedErrorMessage(error) {
  const message = (error && error.message) || "";
  if (message.includes("DCT embedding failed to produce a self-validating payload")) {
    return "DCT 嵌入自校验失败：当前图片可能包含大面积纯白或平坦区域，频域信号被裁剪。请更新后端后重试，或暂时改用 LSB / 更换纹理更丰富的图片。";
  }
  if (message.includes("embedded image is too large to return through WeChat callContainer")) {
    return "当前结果图超过微信云托管 1MB 响应上限。照片类图片请优先改用 DCT，或改用更小图片，或使用网页版/桌面端导出。";
  }
  if (message.includes("Client network socket disconnected before secure TLS connection was established")) {
    return "云存储上传暂时不可用，系统会改为内联传输。请重新点击一次“开始嵌入”。";
  }
  if (message.includes("Failed to call cloud container")) {
    return "云托管调用失败，系统已自动重试；如果仍失败，请稍后再试或换一张更小的 PNG 图片。";
  }
  return message || "嵌入失败。";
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
    algorithm: "lsb",
    message: "",
    imageLocalPath: "",
    filename: "",
    tempUrl: "",
    imageBase64: "",
    result: null,
    resultImagePath: "",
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

  handleAlgorithmChange(event) {
    this.setData({
      algorithm: event.detail.value,
      result: null,
      resultImagePath: "",
      errorMessage: "",
    });
  },

  handleMessageInput(event) {
    this.setData({
      message: event.detail.value,
    });
  },

  async handleSelectImage() {
    this.setData({ busy: true, errorMessage: "", result: null, resultImagePath: "" });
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
        errorMessage: normalizeEmbedErrorMessage(error),
      });
    }
  },

  async handleEmbed() {
    const { algorithm, message } = this.data;
    let { tempUrl, filename, imageLocalPath, imageBase64 } = this.data;
    if (!message.trim()) {
      this.setData({ errorMessage: "请输入要嵌入的文本消息。" });
      return;
    }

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

      const result = await postEmbed({
        temp_url: tempUrl,
        image_base64: imageBase64,
        filename,
        algorithm,
        message,
      });

      if (!result.stego_image_base64) {
        throw new Error("embedding finished but no inline image was returned");
      }

      const resultImagePath = await writeBase64Image(
        result.stego_image_base64,
        result.stego_filename || `stegolab_${algorithm}_stego.png`
      );

      this.setData({
        busy: false,
        imageLocalPath,
        filename,
        tempUrl,
        imageBase64,
        resultImagePath,
        result: decorateEmbedding(result),
      });
    } catch (error) {
      this.setData({
        busy: false,
        result: null,
        resultImagePath: "",
        errorMessage: normalizeEmbedErrorMessage(error),
      });
    }
  },

  async handleSaveImage() {
    if (!this.data.resultImagePath) {
      return;
    }
    try {
      await saveImageToAlbum(this.data.resultImagePath);
      wx.showToast({
        title: "已保存到相册",
        icon: "success",
      });
    } catch (error) {
      this.setData({
        errorMessage: error.message || "保存图片失败。",
      });
    }
  },
});
