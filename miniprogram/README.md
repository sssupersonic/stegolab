# StegoLab Mini Program

## Overview

This directory contains the WeChat mini-program frontend for the public-release workflow:

- `首页`
- `隐写嵌入`
- `隐写检测`
- `隐写提取`

The frontend is designed for:

1. `wx.chooseMedia({ sizeType: ['original'] })`
2. `wx.cloud.uploadFile`
3. `wx.cloud.getTempFileURL`
4. `wx.cloud.callContainer`

## Required Local Edits

Before opening the project in WeChat DevTools, update:

- `miniprogram/env.js`
- `miniprogram/project.config.json`

You must provide:

- your real `AppID`
- your WeChat cloud `envId`
- your cloud hosting `serviceName`

## Pages

- `pages/about`
  Explains PNG/small-image usage suggestions, scope, privacy, and release notes.
- `pages/embed`
  Runs `/api/embed`, reconstructs the returned PNG locally, and lets the user save it.
- `pages/analyze`
  Runs `/api/analyze` and shows protocol-first detection plus model scores.
- `pages/extract`
  Runs `/api/extract` and only reveals text when protocol validation passes.

## Release Notes

- Upload original images whenever possible.
- Prefer PNG and smaller images; phone screenshots are usually PNG.
- Public extraction is protocol-first, not model-only.
- Public detection is protocol-first for app-generated stego images, with model scores shown as auxiliary evidence.
- DCT embedding may switch to a fallback preset for reliable self-validation.
