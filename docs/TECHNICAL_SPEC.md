# PhotoCut 技术规格书

> **场景**：仅有游戏主界面截屏（无 PSD / Figma 分层源文件），需将各 UI icon 切出并交付新项目使用。  
> **示例**：斗地主主 UI 界面截屏 → 设置、商城、金币、按钮等独立透明 PNG 资源包。

---

## 1. 文档信息

| 项 | 内容 |
|---|---|
| 项目名称 | PhotoCut |
| 文档版本 | v1.0 |
| 适用输入 | 单张或多张位图截屏（PNG / JPG / WebP） |
| 不适用输入 | PSD、Figma、矢量源、视频录屏帧序列（需另建流水线） |
| 目标输出 | 带 Alpha 的 PNG 资源、资源清单 manifest、可选多倍率目录 |

---

## 2. 问题定义与约束

### 2.1 业务目标

从一张完整 UI 截屏中，可靠、可复现地提取若干矩形区域内的图标资源，供新游戏/新客户端工程引用，并满足：

- 边缘干净（无白边、无背景残留）
- 尺寸可追溯到源图坐标
- 命名与目录规范统一
- 可批量处理、可人工复核

### 2.2 仅截屏场景的核心约束

| 约束 | 影响 | 应对策略 |
|------|------|----------|
| 无图层信息 | 无法按图层名自动导出 | 人工框选 + 坐标持久化；可选智能预框选 |
| 分辨率固定 | 逻辑尺寸需事后换算 | manifest 记录源图像素坐标与倍率 |
| 可能存在 JPG 压缩 | 块效应、色边 | 优先要求 PNG 截屏；后处理降噪/去色边 |
| 元素相互紧邻 | 自动分割易粘连 | 连通域分割需人工校正 |
| 无按下态/禁用态 | 资源不完整 | 清单中标注缺失态，由新项目程序模拟或补图 |
| 文字 baked 在图内 | 不应作为 icon 导出 | 清单区分「位图 icon」与「应代码渲染的文字」 |
| 版权 | 商用风险 | 文档级声明；正式产品建议重绘或授权 |

### 2.3 非目标（Out of Scope v1）

- 从截屏反推矢量 SVG
- 完整还原 Spines / 粒子 / 序列帧动画
- 自动识别并分离互相重叠的半透明元素（v1 仅支持轴对齐矩形裁剪）
- 无监督端到端替代人工验收

---

## 3. 系统架构

### 3.1 总体流水线

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐
│  截屏导入    │ -> │  标注/框选    │ -> │  裁剪与后处理 │ -> │  导出与清单   │
│  (Input)    │    │  (Annotate)  │    │  (Process)  │    │  (Export)    │
└─────────────┘    └──────────────┘    └─────────────┘    └──────────────┘
       │                   │                   │                   │
       v                   v                   v                   v
  图像元数据           projects/*.json      透明 PNG           manifest.json
  色彩空间检测         矩形 + 命名          去背/裁边          目录树 + 校验
```

### 3.2 模块划分

| 模块 | 职责 | 关键技术 |
|------|------|----------|
| **Importer** | 加载截屏、记录宽高/DPI/格式 | Pillow / OpenCV |
| **Canvas UI** | 缩放平移、矩形框选、多选、吸附 | Web: Canvas+Konva / 桌面: Qt |
| **Annotator** | 保存标注工程（可反复编辑） | JSON Schema 工程文件 |
| **Cropper** | 按矩形从原图裁切 | 整数像素坐标，禁止插值放大 |
| **Matting** | 可选去背（色键 / 角落采样） | 色键、GrabCut（可选） |
| **PostProcess** | 裁透明边、加 padding、压缩 | trim bbox、pngquant |
| **Exporter** | 批量命名、多倍率、manifest | 模板引擎、校验脚本 |
| **Validator** | 漏切检查、空图、尺寸异常 | 规则引擎 |

### 3.3 推荐技术栈（实现参考）

**方案 A — 本地桌面（推荐 v1）**

- Python 3.11+
- PySide6 / PyQt6（标注界面）
- Pillow、numpy、opencv-python（图像处理）
- 打包：PyInstaller

**方案 B — Web 本地工具**

- Electron 或纯浏览器 + 本地文件夹 API
- Canvas 标注层
- 后端可选本地 Python 微服务处理图像

**方案 C — CLI + 轻量 GUI**

- `photocut annotate` 打开 GUI 标注
- `photocut export` 无头批量导出，便于 CI 与脚本化

---

## 4. 数据模型

### 4.1 工程文件 `project.json`

```json
{
  "version": "1.0",
  "source": {
    "path": "screenshots/ddz_lobby_1920x1080.png",
    "width": 1920,
    "height": 1080,
    "hash": "sha256:..."
  },
  "meta": {
    "designWidth": 1920,
    "scale": 1,
    "module": "lobby",
    "notes": "斗地主大厅主界面"
  },
  "regions": [
    {
      "id": "btn_settings",
      "name": "lobby_btn_settings",
      "bounds": { "x": 1820, "y": 24, "w": 72, "h": 72 },
      "tags": ["button", "topbar"],
      "export": {
        "trimAlpha": true,
        "padding": 0,
        "matting": "none",
        "states": ["normal"]
      }
    }
  ]
}
```

**字段说明**

| 字段 | 类型 | 说明 |
|------|------|------|
| `bounds` | 整数像素 | 相对源图左上角，闭区间左上、开区间右下惯例：`[x, x+w)` |
| `trimAlpha` | bool | 是否裁剪完全透明外缘 |
| `padding` | int | 裁切后在四边添加透明边（对齐用） |
| `matting` | enum | `none` / `colorkey` / `auto_corner` |
| `states` | string[] | 状态名，用于多图导出后缀 |

### 4.2 导出清单 `manifest.json`

```json
{
  "version": "1.0",
  "generatedAt": "2026-06-18T12:00:00Z",
  "source": "screenshots/ddz_lobby_1920x1080.png",
  "designWidth": 1920,
  "assets": [
    {
      "id": "btn_settings",
      "file": "lobby/btn_settings.png",
      "width": 72,
      "height": 72,
      "sourceBounds": { "x": 1820, "y": 24, "w": 72, "h": 72 },
      "trimmed": true,
      "ninePatch": null,
      "tags": ["button", "topbar"]
    }
  ]
}
```

### 4.3 目录结构（交付物）

```
output/
  manifest.json
  lobby/
    btn_settings.png
    btn_shop.png
    icon_gold.png
  common/
    badge_red_dot.png
  meta/
    project.json          # 标注工程备份
    source_ref.png          # 源图副本（可选）
```

---

## 5. 截屏专项：标注工作流

### 5.1 截屏采集规范（输入侧）

在切图前，应尽量保证源图质量：

| 要求 | 说明 |
|------|------|
| 格式 | **PNG 优先**；若仅 JPG，质量因子 ≥ 90 |
| 分辨率 | 与新项目目标逻辑分辨率一致或为其整数倍（1x / 2x） |
| 缩放 | 系统截屏使用 **100% 缩放**，避免 OS 缩放导致模糊 |
| 状态 | 每个需要独立导出的 UI 状态单独截屏（若存在多态） |
| 数量 | 一屏切不完时，按 Tab/弹层分多张截屏，工程内可多 `source` |

### 5.2 标注操作规范

1. **导入源图** → 自动读取尺寸，禁止拉伸显示比例失真。
2. **建立资源清单表**（可与 `regions` 同步）：先列名再框选，避免漏切。
3. **矩形框选**：
   - 包含完整阴影与光晕，不要贴死视觉主体。
   - 坐标取整到像素；放大画布时使用整数倍缩放（100% / 200% / 400%）。
4. **命名**：`{模块}_{类型}_{功能}`，如 `lobby_btn_settings`。
5. **分类标签**：`button` / `icon` / `badge` / `ninepatch` / `decoration`。
6. **保存工程**：源图路径变更时通过 hash 告警。

### 5.3 九宫格资源（截屏手动标定）

无设计稿时，在标注界面额外记录 cap insets：

```json
"ninePatch": { "left": 20, "top": 20, "right": 20, "bottom": 20 }
```

导出时除 PNG 外，在 manifest 写入 insets；新项目按引擎格式转换（Unity `.9`、Cocos capInsets 等）。

---

## 6. 图像处理算法

### 6.1 基础裁剪

```
输入: 源图 I, 矩形 (x, y, w, h)
输出: 子图 C = I[y:y+h, x:x+w]
```

- 使用 **最近邻域的整数裁剪**，禁止对裁剪结果做放大。
- 输出色彩模式：**RGBA**（PNG-32）。

### 6.2 透明边裁剪（Trim）

```
1. 计算 Alpha > ε 的像素外接矩形 (ε 默认 1)
2. 可选: 保留 padding 像素扩展
3. 更新 manifest 中最终 width/height
```

用于去掉框选时多留的透明或纯色边距；**带外发光**的资源应关闭 trim 或减小 ε。

### 6.3 去背策略（仅截屏常用）

| 方法 | 适用 | 参数 | 风险 |
|------|------|------|------|
| **不处理** | icon 本身在截屏中即为透明底（罕见） | — | 无 |
| **色键 Color Key** | 按钮背后是纯色（绿幕/纯黑底） | `keyColor`, `tolerance` | 抗锯齿边缘发绿/发白 |
| **角落采样** | 背景为近似纯色 | 取四角主色作 key | 角落有内容时失效 |
| **手动蒙版** | 不规则边缘 | 标注多边形（v2） | 人力成本高 |

**色键伪代码**

```python
def colorkey_rgba(img, key_rgb, tolerance):
    rgb = img[..., :3].astype(int)
    dist = np.max(np.abs(rgb - key_rgb), axis=-1)
    alpha = np.where(dist <= tolerance, 0, 255)
    img[..., 3] = alpha
    return img
```

**建议**：斗地主类复杂渐变背景上的 icon，**不做自动去背**；框选时只框 icon 本身，背景由矩形排除。仅当 icon 在截屏中为纯色底板时可色键。

### 6.4 压缩

- 默认：PNG 无损
- 可选：`pngquant` 或 `oxipng`，在 SSIM 或肉眼确认后批量应用
- 记录 `manifest.compression` 字段便于回溯

### 6.5 智能预框选（可选增强）

仅作辅助，**不能替代人工**：

1. **边缘检测**（Canny）+ 轮廓外接矩形 → 候选框
2. **MSER / 连通域** → 过滤面积、宽高比
3. **模板匹配**（已有少量样本时）→ 找同类按钮

输出写入 `regions` 的 `suggested: true`，人工确认后改为正式导出。

---

## 7. 多倍率策略（仅截屏）

截屏通常只有 **一个物理分辨率**，多倍率处理方式：

| 策略 | 做法 | 适用 |
|------|------|------|
| **单倍率交付** | 只导出 1x，manifest 标 `designWidth` | 新项目可缩放 |
| **整数倍缩放出 0.5x** | 自研 downscale（Lanczos）生成 @0.5 | 源图为 2x 设计 |
| **禁止上采样** | 不得将 1x 截屏放大冒充 2x | 全场景 |

**规则**：manifest 必须声明 `sourcePixelRatio`，避免新项目误用尺寸。

```json
"sourcePixelRatio": 2,
"logicalWidth": 960
```

逻辑宽 = 源图像素宽 / sourcePixelRatio。

---

## 8. 命名与分类规范

### 8.1 文件命名

```
{module}_{category}_{name}[_{state}].png
```

| 段 | 示例 | 说明 |
|----|------|------|
| module | `lobby`, `room`, `common` | 界面模块 |
| category | `btn`, `icon`, `bg`, `badge` | 资源类型 |
| name | `settings`, `gold` | 语义名 |
| state | `pressed`, `disabled` | 可选 |

- 全小写，下划线分隔
- 禁止中文、空格、特殊字符

### 8.2 不建议从截屏切割的内容

| 类型 | 原因 | 新项目做法 |
|------|------|------------|
| 动态数字（金币数量） | 会糊、无法本地化 | Label + 数字图集或 TTF |
| 长文案标题 | 分辨率依赖 | 文本组件 |
| 全屏背景 | 体积大、难适配 | 分层背景或程序化 |
| 用户头像 | 内容不确定 | 默认头像 + 网络加载 |

---

## 9. 质量控制

### 9.1 自动化校验（Export 后）

| 检查项 | 规则 | 失败处理 |
|--------|------|----------|
| 空图 | 非透明像素数 < 阈值 | 报错 |
| 尺寸过小 | w 或 h < 2 | 警告 |
| 尺寸过大 | 超过源图 50% | 警告（可能框错） |
| 重复命名 | file 冲突 | 报错 |
| 清单完整 | 资源表 vs regions 数量 | 报告缺失 |
| Alpha 白边 | 四边 1px 近白不透明 | 警告（JPG 残留） |

### 9.2 人工验收

- 棋盘格背景检查透明与边缘
- 200% 放大看锯齿与色边
- 在新项目首屏 **试装 10 个代表资源** 后再全量导出
- 同组按钮视觉权重一致

### 9.3 回归

源图或 `project.json` 变更后，一键重新 `export`；通过 `source.hash` 与 manifest 对比保证可复现。

---

## 10. CLI 接口（建议）

```bash
# 初始化工程
photocut init --source screenshot.png --out ./project

# 打开标注 GUI
photocut annotate ./project

# 批量导出
photocut export ./project --out ./output

# 校验
photocut validate ./output

# 可选：智能建议框
photocut suggest ./project --min-area 100
```

---

## 11. 与新项目对接

### 11.1 引擎引用方式

| 引擎 | 建议 |
|------|------|
| **Cocos Creator** | `resources/ui/` + Sprite；九宫格在 Sprite 组件设置 capInsets |
| **Unity** | `Assets/UI/Sprites/`；九宫格用 Sprite Editor Border |
| **微信小游戏** | 分包 + `manifest` 生成资源表；注意包体，开启压缩 |
| **Web** | Webpack/Vite 按 manifest 构建 import map |

### 11.2 逻辑尺寸换算

```
logicalW = pixelW / sourcePixelRatio
logicalH = pixelH / sourcePixelRatio
```

UI 布局使用逻辑尺寸；贴图使用导出 PNG 像素尺寸。

### 11.3 缺失交互态

截屏往往只有 normal 态，manifest 增加：

```json
"missingStates": ["pressed", "disabled"],
"fallback": "tint"   // 新项目用代码压暗 15% 模拟 pressed
```

---

## 12. 风险与合规

1. **版权**：截屏源自第三方游戏时，切出的 icon 仍可能构成著作权侵权；技术文档不构成法律意见，商用前需法务评估或重绘。
2. **商标**：斗地主相关 Logo、角色形象需单独审查。
3. **字体**：截屏内文字若被误切为图，可能附带字体授权问题。

---

## 13. 实施里程碑

| 阶段 | 交付 | 周期（参考） |
|------|------|--------------|
| **M1** | 导入 + 矩形标注 + JSON 工程 + 批量 PNG 导出 | 1–2 周 |
| **M2** | Trim、manifest、validate CLI | 1 周 |
| **M3** | 色键去背、九宫格 insets、多 source 工程 | 1 周 |
| **M4** | 智能建议框、压缩流水线 | 可选 |

---

## 14. 附录

### 14.1 斗地主大厅常见切图清单（模板）

| ID | 建议命名 | 类型 | 备注 |
|----|----------|------|------|
| top_settings | lobby_btn_settings | button | 不含文字则用代码 |
| top_shop | lobby_btn_shop | button | |
| currency_gold | lobby_icon_gold | icon | 不含数字 |
| currency_diamond | lobby_icon_diamond | icon | |
| badge_red_dot | common_badge_red_dot | badge | |
| dialog_bg | common_bg_dialog | ninepatch | 需标 insets |
| btn_close | common_btn_close | button | |

### 14.2 参考依赖版本

```
Python >= 3.11
Pillow >= 10.0
numpy >= 1.24
opencv-python >= 4.8   # 可选，智能建议
PySide6 >= 6.5         # GUI
```

### 14.3 修订记录

| 版本 | 日期 | 说明 |
|------|------|------|
| v1.0 | 2026-06-18 | 首版：仅截屏输入场景 |

---

*本文档描述 PhotoCut 在「仅有截屏」条件下的技术方案，作为开发与验收依据。*
