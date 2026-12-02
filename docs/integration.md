# 整合指南：把前方路面起伏估測接進你的系統

**一句話**：給一段前方攝影機的連續影像（依時間順序），每一幀輸出自車道前方數公尺到最遠 45 m 的路面**高度**與**坡度**隨距離變化的剖面；有些幀會刻意不輸出（見[什麼時候沒有輸出](#什麼時候沒有輸出)）。

入口是 [`libs/inference/pipeline_clrnet.py`](../libs/inference/pipeline_clrnet.py) 的 `infer_one_clrnet()`。`utils/` 底下的 runner 和 `pipeline.py` 是早期的 ELSED 流程，整合時用不到。

## 名詞

| 名詞 | 意思 |
|---|---|
| 自車道 | 車子正在開的那一條車道，由左右兩條標線夾出。本模組只看這一條 |
| 剖面 | 一幀的輸出：前方每個距離 z 上的路面高度與坡度 |
| 序列 | 一段**連續**的影像（同一趟、中間沒跳）。車道寬是跨幀累積量出來的，所以每段序列要用一個新的量寬器 |
| 量寬器 | `width_calibrator(...)` 建出的物件，記住這段序列量到的車道寬。程式碼裡叫 `cal` |
| 近場 | 畫面最下方、離車最近的一段路面。車道寬只在這裡量，因為這裡的路面跟車子在同一個平面上 |
| `w_real` | 車道寬（m，兩條標線中心到中心）。方法用它當尺，把影像上的寬度換成距離 |
| θ0 | 相機光軸相對近處路面的俯仰角 |
| CLRNet | 公開的 2D 車道線偵測網路（CVPR 2022），本模組的第一步 |

## 你需要準備的東西

| 東西 | 說明 |
|---|---|
| Python 3.12＋[uv](https://docs.astral.sh/uv/) | 套件管理用 uv |
| NVIDIA GPU | CLRNet 跑在 GPU 上。要裝 CUDA 版 torch（見安裝步驟 3） |
| CLRNet 原始碼 | `git clone https://github.com/Turoad/CLRNet`（Apache-2.0）。不用編譯：它要編譯的 NMS 和 mmcv 已經在 `lane_detector.py` 換成純 Python 版本 |
| CLRNet 權重 | **建議用在 OpenLane 上微調過的權重 `ft_B_full_ep10.pth`，請向作者索取**（README 的數字都是用它跑的）。另一個選擇是公開的 CULane 權重 `culane_dla34.pth`（CLRNet 的 GitHub Releases），但它會把遠處的路畫成平的，所以設定檔只讓它輸出到 20 m |
| 相機參數 | 焦距 f_x、f_y（px）和相機離地高度（m），條件見[相機的要求](#相機的要求) |
| 累積行駛距離 | 每幀的里程（m），從 0 開始累加就好。量寬器用它判斷車道寬可能已經變了多少 |

## 安裝

```bash
git clone https://github.com/White-Whale-0808/lane-width-road-elevation.git
cd lane-width-road-elevation

# 1. 告訴程式 CLRNet 在哪（寫進 .env，程式啟動時會自動讀）
echo "CLRNET_ROOT=C:/path/to/CLRNet" >> .env        # 含 clrnet/ 資料夾的那一層

# 2. 裝套件（--frozen：照 uv.lock 裝，不需要 ELSED；--group clrnet：CLRNet 需要的三個小套件）
uv sync --frozen --group clrnet

# 3. 換成 CUDA 版 torch（PyPI 上的 Windows torch 只有 CPU 版）
uv pip install "torch==2.10.0+cu126" "torchvision==0.25.0+cu126" --index-url https://download.pytorch.org/whl/cu126
```

⚠ 裝完之後一律用 `uv run --no-sync python ...` 或直接用 `.venv` 裡的 python。不加 `--no-sync` 的 `uv run` 會把 torch 換回 CPU 版。

驗證：`uv run --no-sync python -m pytest`（純幾何單元測試，約 2 秒，不需要影像、權重或 GPU）。

## 設定權重

權重、前處理、偵測門檻三者必須一起換，因為兩組權重是用不同的前處理訓練的，前處理配錯會漏掉很多線（例：CULane 權重少裁影像頂端，偵測率從 86 % 掉到 66.5 %）。用微調權重時，把 [`config/lane_detector_clrnet.yaml`](../config/lane_detector_clrnet.yaml) 改成：

```yaml
clrnet:
  weights: C:/path/to/ft_B_full_ep10.pth
  conf_threshold: 0.3
  cut_frac: 0.0
  mode: naive
  img_w: 800
  img_h: 320

fitting:
  # ……其餘不動……
  max_depth_m: null      # 微調權重不設 20 m 上限（README 的 45 m 結果就是這樣跑的）
```

用公開 CULane 權重的話，設定檔不用改（它就是預設值）。權重放在 `CLRNET_ROOT/culane_dla34.pth`。

## 相機的要求

方法用針孔相機模型，把影像上的車道寬換算成距離，所以相機要滿足下面幾點，否則距離和高度都會錯：

1. **大致水平安裝**：光軸跟路面的夾角在 1° 以內。⚠ 量寬器會拒絕 |θ0| > 1° 的幀（那種窗通常落在坡度轉折上，量出的寬會偏），所以如果相機往下傾斜好幾度，**每一幀都會被拒絕、永遠沒有輸出**。相機裝歪的話，要先用旋轉的 homography 把影像轉正。
2. **主點在影像正中央、沒有鏡頭畸變**。如果不是，要先校正成這樣的虛擬相機；做法可以參考 [`openlane_module/convert_openlane.py`](../openlane_module/convert_openlane.py) 的 `warp_image`（H = K_virt·K_src⁻¹）。
3. **焦距要換成縮放後的值**：影像會先縮成 `config/inference_road_lane_segmentation.yaml` 的 `input.resize_size`（預設 512×1024，高×寬），所以 f_x = 原始 f_x × 1024 / 原始寬，f_y = 原始 f_y × 512 / 原始高。只知道水平視角 HFOV 的話：原始 f = 原始寬 / (2·tan(HFOV/2))。
4. **相機離地高度**要準：用來推算近場距離。

## 呼叫範例

下面這段程式碼在 CARLA 開發資料（Town03 上坡，120 幀）上用兩種權重實際跑過。

```python
from utils.env_setup import setup_env
setup_env()   # 讀 .env（CLRNET_ROOT 等）；要在 import cv2／torch 之前呼叫

import yaml
from libs.inference.lane_detector import CLRNet
from libs.inference.pipeline_clrnet import infer_one_clrnet
from libs.inference.pitch_estimation import width_calibrator

cfg = yaml.safe_load(open("config/inference_road_lane_segmentation.yaml", encoding="utf-8"))
ccfg = yaml.safe_load(open("config/lane_detector_clrnet.yaml", encoding="utf-8"))
fit, lf, pe = ccfg["fitting"], cfg["lane_fitting"], cfg["pitch_estimation"]

H, W = cfg["input"]["resize_size"]     # 影像會先縮到 H×W（預設 512×1024）
f_x, f_y, h = 512.0, 455.0, 1.08       # 換成你的相機：縮放後的焦距（px）、離地高度（m）

detector, cut_frac, mode = CLRNet.from_config(ccfg["clrnet"], device="cuda")   # 整個程式載一次
options = dict(
    cut_frac=cut_frac, detector_mode=mode,
    tail=fit["tail"], refine=fit["refine"], nearfield_source=fit["nearfield_source"],
    ego_guard=fit["ego_guard"], keep_wide=fit["keep_wide"],
    scale_tolerance=fit["scale_tolerance"], widening_cut=fit["widening_cut"],
    max_depth_m=fit["max_depth_m"], samples_per_meter=lf["samples_per_meter"],
    method=pe["method"], last_resort_lane_width=fit["last_resort_lane_width"])

cal = width_calibrator(fit["width_filter"], f_x, f_y, H, h)   # 每段連續影片建一個新的
# frames：[(影像路徑, 累積行駛距離 m), ...]，依時間順序
for image_path, dist_m in frames:
    cal.advance_to(dist_m)
    res = infer_one_clrnet(detector, image_path, (H, W), lf["num_samples"], f_x, f_y, h,
                           w_real_calibrator=cal, **options)
    pc = res["pitch_curve"]
    if pc["pitch_at"] is None:
        continue                       # 這幀不輸出，原因在 res["w_real_status"]、res["scale_check"]
    z = pc["z_samples"]                # 前方距離（m），200 點
    height = pc["y_samples"]           # 各距離的路面高度（m）
    pitch = pc["pitch_samples"]        # 各距離的路面坡度（度）
```

`image_path` 目前只接受**檔案路徑**（內部用 `PIL.Image.open` 讀）。如果你手上是記憶體裡的影像陣列，可以先存檔，或包成 `io.BytesIO`。

設定檔裡每個選項旁邊都寫了它是怎麼量出來的；整合時照預設值就好，不用改。

## 輸出格式

`infer_one_clrnet` 回傳一個 dict，整合時會用到的欄位：

| 欄位 | 內容 |
|---|---|
| `pitch_curve["pitch_at"]` | 函式：`pitch_at(z)` → 距離 z（m）的坡度（度）。**`None` 代表這幀沒有輸出** |
| `pitch_curve["z_samples"]` | 前方距離（m），由近到遠 200 點，範圍是 `z_visible_min`～`z_visible_max` |
| `pitch_curve["y_samples"]` | 每個距離的路面高度（m）。以**相機**為 0、往上為正，所以平路上大約是 −相機高度。要「相對於車子腳下路面」就加上相機高度 |
| `pitch_curve["pitch_samples"]` | 每個距離的坡度（度），正值＝往前越來越高（上坡）。是相對相機光軸的角度 |
| `w_real_used` | 這幀用的車道寬（m）；沒有就是 `None` |
| `w_real_status` | 車道寬從哪來，見下表 |
| `scale_check` | 尺度檢查結果，見下表 |
| `ego_guard` | 自車道線對的檢查結果（`ok`、`wide_kept` 等，除錯用） |
| `widening_cut_m` | 前方車道開始變寬（例如出現轉彎車道）時，輸出在這個距離截斷；沒截斷就是 `None` |

座標方向：z 往前，高度往上，單位都是公尺。實測例子：相機高 2.116 m 的 CARLA 平路，近處 `y_samples` ≈ −2.111。

## 什麼時候沒有輸出

方法寧可不輸出，也不輸出一個可能錯的剖面。`pitch_curve["pitch_at"] is None` 時，看這兩個欄位就知道原因：

| 欄位＝值 | 意思 | 常見情況 |
|---|---|---|
| `w_real_status = "no_anchor"` | 這段序列還沒量到可信的車道寬 | 序列剛開始幾幀；或相機不夠水平（見上面相機的要求第 1 點） |
| `scale_check = "mismatch"` | 這幀選到的線對寬度，跟正在用的車道寬差超過 30 % | 選錯線、車道寬變了 |
| `scale_check = "held_unchecked"` | 這幀沒量到新寬度，只能沿用舊的，而線對又遠到無法檢查 | 爬到坡頂、近處看不到標線 |
| 其他（寬度與檢查都正常） | 左右兩條線在影像上重疊的距離太短，算不出剖面 | 標線被遮住、路口 |

`w_real_status` 有值的時候：`measured`＝這幀量到並更新、`held`＝沿用這段序列之前量到的、`single_frame`＝序列還沒累積夠，先用這幀自己的量測。

在 CARLA 上坡 120 幀的實測中，微調權重有 101 幀有輸出，CULane 權重有 94 幀。沒有輸出的幀都是 `held_unchecked`（坡頂附近）。

## 限制

- **只估自車道**，而且要看得到左右兩條標線；沒有標線的路不能用。
- **一定要依時間順序餵連續的幀**。車道寬是跨幀累積的，把不同路段混在同一個量寬器裡，車道寬會錯。換一段影片就重建 `cal`。
- 車道寬就是尺：寬度錯 x %，距離就錯 x %。所以有尺度檢查，但它擋不住「每幀都一致地錯」的情況（例如把電車軌道當成車道線）。
- 前方車道變寬（例如出現轉彎車道）會被誤看成上坡，所以輸出會在變寬處截斷，輸出範圍因此變短。
- 準確度、與其他方法的比較、已知弱點，見 [README](../README.md) 的「成果一覽」與「已知限制」。
