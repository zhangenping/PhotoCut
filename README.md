# PhotoCut

从游戏/UI **截屏**中框选并批量导出 icon 资源的桌面工具（Python + PySide6）。

## 功能

- 导入截屏，创建可保存的标注工程（`project.json`）
- **智能切图**：自动识别前景 icon/立绘，对齐 80×80、100×100 等常用尺寸
- 可选/取消各选区，导出时仅处理已勾选区域
- 画布框选矩形区域，编辑名称、标签、去背、透明边裁剪
- 批量导出透明 PNG + `manifest.json`
- **AI 智能去背** + **主界面背景智能修复**（前景/背景分离）
- 导出结果自动校验

## 环境要求

- Python 3.11+
- Windows / macOS / Linux

## 安装

```bash
cd f:\PhotoCut
# 需要 Python 3.11+（若无默认版本，可用 uv / py 指定 3.12）
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

## 使用

### 1. 创建工程

```bash
photocut init --source path\to\screenshot.png --out .\projects\lobby --module lobby
```

### 2. 样本智能分析（推荐）

**先框选一个准确选区作为样本，再点「样本智能分析」**：

1. 用「新建框选」在任意一个 icon 上框出准确区域（可手动输入 100×100 等尺寸）
2. 点击选中该选区（蓝色实线）
3. 点工具栏 **「样本智能分析」** 或右侧 **「以样本分析」**
4. 系统按样本的 **位置 + 宽高** 推断其余 icon 网格
5. 在列表中取消不需要的选区 → 导出

> 打开工程时 **不再自动全屏分析**，避免不准确的大框。

```bash
photocut detect .\projects\ddz_lobby --reference region_xxx --repair-bg
```

### 3. 打开标注界面

双击 **`run.bat`** 即可打开 GUI（无需参数）。

或命令行：

```bash
photocut annotate .\projects\lobby
```

打开空界面（再新建/打开工程）：

```bash
photocut annotate
```

**操作说明**

| 操作 | 说明 |
|------|------|
| 左键拖拽 | 框选新区域 |
| 左键点击区域 | 选中 |
| Ctrl + 滚轮 | 缩放 |
| 中键 / 右键拖拽 | 平移画布 |
| 工具栏「保存」 | 写入 `project.json` |
| 工具栏「导出」 | 输出到 `<工程>/output/`（自动 AI 去背） |

### 去背设置（右侧「去背」）

| 模式 | 适用场景 |
|------|----------|
| **AI 智能去背（推荐）** | 斗地主入口 icon 等带底板/渐变底的切图 |
| 不去背 | 背景本身就要保留 |
| 角落色键 | 纯色背景、快速处理 |
| 指定色键 | 已知背景 RGB 时手动指定 |

- 新建区域默认 **AI 智能去背**
- 首次使用 AI 会下载模型（约 170MB），需联网
- 若模型下载失败，会自动降级为「边缘泛洪」去纯色背景
- 导出时勾选 **「裁剪透明边」** 可去掉多余透明区域

### 主界面背景修复（分层重建）

切出 icon 后，若希望 **原位置变回干净背景**（方便新项目把 icon 单独叠上去）：

1. 工具栏勾选 **「导出时修复主界面背景」**
2. 框选并导出所有需要拆出的入口/按钮（去背模式建议 AI）
3. 导出后会额外生成：
   - `lobby/lobby_bg_repaired.png` — 去掉 icon 并智能填补后的整屏背景
   - `lobby/lobby_bg_removal_mask.png` — 修复区域蒙版（调试用）

命令行：

```bash
photocut export .\projects\ddz_lobby --repair-bg
```

**新项目用法**：底层铺 `lobby_bg_repaired.png`，上层按坐标摆放切出的透明 icon。

| 修复算法 | 说明 |
|----------|------|
| `hybrid`（默认） | OpenCV 快速填补 + LaMa 融合，推荐 |
| `opencv` | 速度快，适合小面积、渐变背景 |
| `lama` | 需 `pip install simple-lama-inpainting`，大面积效果更好 |

**AI 美化**（默认开启）：修复后自动统一色调、匹配噪点、柔化接缝；OpenCV 模式下会尝试 LaMa 二次精修。

```bash
pip install "photocut[lama]"   # 或 pip install simple-lama-inpainting
photocut export .\projects\ddz_lobby --repair-bg --inpaint hybrid
photocut export .\projects\ddz_lobby --repair-bg --inpaint lama
photocut export .\projects\ddz_lobby --repair-bg --no-beautify   # 关闭 AI 美化
```

GUI 工具栏可切换 **修复算法**、勾选 **AI 美化**；菜单 **工具 → AI 美化主界面背景** 可只重新生成背景（不必重导全部 icon）。

> 一次切很多入口时，建议 **全部框选完再一次导出修复**，并尽量让每个选区贴紧 icon（避免整块过大），效果比逐个导出更好。

### 4. 命令行导出

```bash
photocut export .\projects\lobby --out .\output
```

### 5. 校验导出结果

```bash
photocut validate .\output --project .\projects\lobby
```

## 工程目录结构

```
projects/lobby/
  project.json          # 标注工程
  screenshots/
    screenshot.png      # 源截屏副本
  output/               # 导出目录（GUI 导出默认位置）
    manifest.json
    lobby/
      xxx.png
    meta/
      project.json
```

## 导出清单

`manifest.json` 记录每个资源的文件路径、尺寸、源图坐标、九宫格等信息，便于接入 Cocos / Unity / 小游戏等项目。

详细技术说明见 [docs/TECHNICAL_SPEC.md](docs/TECHNICAL_SPEC.md)。

## 开发

```bash
pip install -e .
python -m photocut --help
```

## 许可

请确保截屏来源符合版权要求；商用前建议重绘或取得授权。
