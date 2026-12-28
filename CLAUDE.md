# 專案背景

目標：由網球片搵出每位球手有優先次序嘅技術改善位，並追蹤有冇進步，同時盡量慳 token。球手人數可以每條片唔同。
用法同參數睇 README.md。

## 現況

- 揮拍偵測：只用模擬數據測過（10 次中 10 次，見 test_swings.py）。
- 骨架偵測同出圖：只用一張真人相片整成嘅短片測過。
- 目前限制：每條片最多兩個人，分界線每邊一個（A、B）。
- 未用真實網球片測過。門檻 2.5 同 5 係估計值，要用試片調校。

## 規則

- 唔好將影片、CSV、strips/ 或模型檔 commit。片入面係真人，屬私人內容。
- 唔好逐格睇片。只執行腳本，長輸出寫入 log，只睇最後幾行。
- 唔好讀 coarse.csv 同 pose.csv 全文，要睇就用 pandas 計摘要。
- 只用 ultralytics 官方嘅 yolo11s-pose.pt。.pt 檔可以執行程式碼，唔好用第三方權重。
- 保留 1_pose.py 嘅 YOLO_AUTOINSTALL=false，並保持 `yolo settings sync=False`。
- 真實影片只喺使用者自己部電腦處理，唔好上載。
- 每位球手同自己之前嘅片比較，鏡頭位置要相近。

## 設計決定

- 用真實時間戳，唔用格數除 fps，因為手機片 fps 會浮動。
- 用軀幹長度做尺，唔用肩寬，因為側身時肩寬會縮到近 0。
- 按場地位置分 A、B，唔用追蹤編號，因為編號會中途換人。
- 信心低過 0.5 嘅關節當冇數據，否則 (0,0) 會變成假揮拍。

## 現有替代方案(2026-12-28 搜尋,全部未試過)

- App:TennisCoach.app、SwingVision、TennisFlow。
- 開源:realtydev/OpenCourtVision(MIT,用擊球聲加手腕速度,pose 部分仲係 WIP)、xiaollz/tennis_analyzer(MIT,YOLO Pose)、Skchan021101/tennis-analyzer(同職業球手比較)。
- 本 repo 嘅定位:本機處理、每位球手長期追蹤。如果現成 app 已經夠用,就唔使再開發。

## 下一步

1. 用 3 分鐘試片跑完整流程,對片核實 swings.csv。
2. 同一段試片試一個現成 app,比較結果。
3. 如果繼續開發:加擊球聲偵測,減少將空揮當成擊球。參考他人代碼前先查授權。
4. 調校門檻,然後先跑全片。

## 之後先做(要使用者同意先開始)

- 取消兩人上限:支援任意人數,每人有名同慣用手,交叉或換邊都要認得返。
- 授權:repo 已經公開,LICENSE 係 MIT。ultralytics 係 AGPL-3.0,呢點仲未解決,要決定:改用 AGPL-3.0,或者換走 ultralytics(先試 RTMPose,要核實代碼同權重授權)並保留 MIT。
