# tennis-swing-lab

由長片搵出網球揮拍，輸出數據同三連圖，再交畀 AI 點評。影片處理全部喺本機做。

## 安裝

需要 ffmpeg 同 Python（喺 3.13 測試過）。

```bash
python3 -m venv v && source v/bin/activate
pip install -r requirements.txt
yolo settings sync=False   # 關閉 ultralytics 匿名使用統計
python test_swings.py      # 應該見到 OK
```

## 使用

```bash
# 0. 先剪 3 分鐘試片
ffmpeg -ss 600 -i match.mp4 -t 180 -c copy test.mp4

# 1. 粗掃，搵有動作嘅時段
python 1_pose.py test.mp4 coarse.csv 5 y 540
python 2_segments.py coarse.csv R R

# 2. 精掃，搵揮拍
python 1_pose.py test.mp4 pose.csv 30 y 540 segments.csv
python 3_swings.py pose.csv R R

# 3. 每人出 8 張三連圖
python 4_strips.py test.mp4 pose.csv 8
```

| 參數 | 意思 |
|---|---|
| `y 540` | 底線後面拍：腳低過 540px 係 A（近鏡），其餘係 B |
| `x 960` | 側面拍：左邊係 A，右邊係 B |
| `R R` | A、B 嘅慣用手，左手用 `L` |
| 最後加數字 | 門檻。`2_segments.py` 預設 2.5，`3_swings.py` 預設 5；假揮拍多就調高，漏咗就調低 |

## swings.csv

| 欄位 | 意思 |
|---|---|
| `t` | 手腕最快一刻（秒），只係接近擊球點 |
| `speed` | 手腕相對身體嘅速度（軀幹長度／秒） |
| `elbow_deg` | 手肘角度，180 係伸直 |
| `wrist_above_shoulder` | 正數係手腕高過膊頭（以軀幹長度計） |

## 限制

- 鏡頭要固定。角度係 2D 估算，只適合同一鏡頭位置、同一個人自己比較。
- 每邊只取最大嗰個人，雙打或者隔籬場嘅人要先裁走。
- 中途換邊要先將片分開。
- 唔會分辨正手、反手定發球。
