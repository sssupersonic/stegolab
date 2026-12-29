const MAX_INLINE_FALLBACK_BYTES = 650 * 1024;

function sanitizeFilename(name) {
  const fallback = `image_${Date.now()}.png`;
  if (!name) {
    return fallback;
  }
  const cleaned = name.replace(/[^\w.\-]/g, "_");
  return cleaned || fallback;
}

function createUploadNonce() {
  return `${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
}

function chooseOriginalImage() {
  return new Promise((resolve, reject) => {
    wx.chooseMedia({
      count: 1,
      mediaType: ["image"],
      sourceType: ["album", "camera"],
      sizeType: ["original"],
      success(res) {
        if (!res.tempFiles || !res.tempFiles.length) {
          reject(new Error("No image was selected."));
          return;
        }
        resolve(res.tempFiles[0]);
      },
      fail(err) {
        reject(new Error(err.errMsg || "Failed to choose image."));
      },
    });
  });
}

function uploadImageToCloud(localPath, filename) {
  const cloudPath = `stegolab/uploads/${createUploadNonce()}_${sanitizeFilename(filename)}`;
  return new Promise((resolve, reject) => {
    wx.cloud.uploadFile({
      cloudPath,
      filePath: localPath,
      success(res) {
        resolve(res.fileID);
      },
      fail(err) {
        reject(new Error(err.errMsg || "Failed to upload image to cloud storage."));
      },
    });
  });
}

function resolveTempUrl(fileID) {
  return new Promise((resolve, reject) => {
    wx.cloud.getTempFileURL({
      fileList: [fileID],
      success(res) {
        const file = res.fileList && res.fileList[0];
        if (!file || !file.tempFileURL) {
          reject(new Error("Failed to resolve cloud temp URL."));
          return;
        }
        resolve(file.tempFileURL);
      },
      fail(err) {
        reject(new Error(err.errMsg || "Failed to resolve cloud temp URL."));
      },
    });
  });
}

function readFileAsBase64(localPath) {
  return new Promise((resolve, reject) => {
    wx.getFileSystemManager().readFile({
      filePath: localPath,
      encoding: "base64",
      success(res) {
        resolve(String(res.data || ""));
      },
      fail(err) {
        reject(new Error(err.errMsg || "Failed to read local image."));
      },
    });
  });
}

async function prepareImageUpload() {
  const picked = await chooseOriginalImage();
  const filename = sanitizeFilename(picked.originalFileObj && picked.originalFileObj.name);
  const upload = {
    localPath: picked.tempFilePath,
    size: picked.size || 0,
    filename,
    fileID: "",
    tempUrl: "",
    imageBase64: "",
    transportMode: "cloud",
    uploadWarning: "",
  };

  try {
    upload.fileID = await uploadImageToCloud(upload.localPath, filename);
    upload.tempUrl = await resolveTempUrl(upload.fileID);
    return upload;
  } catch (error) {
    if (upload.size > MAX_INLINE_FALLBACK_BYTES) {
      throw error;
    }
    upload.imageBase64 = await readFileAsBase64(upload.localPath);
    upload.transportMode = "inline";
    upload.uploadWarning = "Cloud upload was skipped because cloud storage was unavailable. The image will be sent inline for this request.";
    return upload;
  }
}

function writeBase64Image(base64Content, filename) {
  const targetName = sanitizeFilename(filename || "stegolab_result.png");
  const tempFilePath = `${wx.env.USER_DATA_PATH}/${Date.now()}_${targetName}`;
  const buffer = wx.base64ToArrayBuffer(base64Content);
  return new Promise((resolve, reject) => {
    wx.getFileSystemManager().writeFile({
      filePath: tempFilePath,
      data: buffer,
      encoding: "binary",
      success() {
        resolve(tempFilePath);
      },
      fail(err) {
        reject(new Error(err.errMsg || "Failed to write the generated PNG."));
      },
    });
  });
}

function saveImageToAlbum(filePath) {
  return new Promise((resolve, reject) => {
    wx.saveImageToPhotosAlbum({
      filePath,
      success: resolve,
      fail(err) {
        reject(new Error(err.errMsg || "Failed to save the image to the album."));
      },
    });
  });
}

module.exports = {
  prepareImageUpload,
  saveImageToAlbum,
  sanitizeFilename,
  writeBase64Image,
};
