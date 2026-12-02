# Báo cáo Day 18

Mã số: 2A202603229
Link fork GitHub: https://github.com/phdang95/K5-L2L3-Lab-Day18-PhanHaiDang-2A202603229-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (T4 GPU)

## 1. Dữ liệu và rà nhãn

Kết quả chạy `python scripts/lab.py labels` trên bộ nhãn đã rà:
- Tập `test` (24 ảnh `test_real`): **109 `car`, 37 `person`** (giữ nguyên 135, chỉnh 5, thêm 6, xóa 3).
- Tập `train` (30 ảnh `real_train`): **140 `car`, 13 `person`** (giữ nguyên 148, chỉnh 1, thêm 4, xóa 28).

Lỗi gán nhãn phổ biến của pre-label YOLO26x là gán nhầm phần nắp capo/taplo xe đang quay ở mép dưới ảnh thành `car`, bỏ sót người/xe nhỏ trong vùng tối hoặc bị che khuất, và cắt hộp `person` ngang cổ dưới ô vuông xám che mặt bảo mật. Trường hợp khó quyết định: ở ảnh `r053`, có xe tải trắng ở làn đối diện bị bụi cây che phần dưới (quyết định gán `car` ôm sát phần nhìn thấy) cùng 2 box `car` giả ở taplo mép dưới phải xóa bỏ; ở ảnh `r028`, nhiều xe và người đứng sát nhau trong bãi đỗ xe ngược sáng nên cần phóng to rà từng box và bỏ qua vật nhỏ hơn 12×12 px.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 63.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 55.8 | 62.5 | 49.1 | 89.3 |
| synth_only | 32.2 | 38.9 | 25.6 | 95.5 |

`synth_only` đạt **95.5** AP50 trên ảnh mô phỏng nhưng chỉ đạt **32.2** AP50 trên ảnh thật (Domain gap = **63.3** điểm AP50, Recall trên ảnh thật chỉ còn **24.0**). Quan sát `results/synth_only_misses.jpg` (điển hình là ảnh `r028` bãi đỗ xe ngược sáng và các ảnh có bóng cây loang lổ), model bỏ sót hàng loạt xe và người đi bộ đứng trong vùng tối, dưới bóng râm hoặc bị cắt một phần thân ở rìa ảnh. Nguyên nhân là ảnh thật có tương phản ánh sáng mạnh, ngược sáng và bóng đổ phức tạp, khác hẳn ảnh render từ CARLA vốn có ánh sáng phẳng, màu sắc đồng nhất và biên vật thể sắc nét.

## 3. Quá trình thử nghiệm

Các thử nghiệm giữ seed mặc định `0`, dùng ảnh mô phỏng lấy ngẫu nhiên theo `synth.count` từ 448 ảnh CARLA trong `data/synth.csv` (không dùng file loại ảnh ngoài):

1. **`thu1` (`real: 1`, `synth.count: 200`, 400 bước, `imgsz: 480`, `freeze: 10`):**
   - *Giả thuyết:* Thêm 200 ảnh mô phỏng vào 30 ảnh thật giúp model học thêm hình dạng `car` và `person` để tăng AP50 thật.
   - *Kết quả:* AP50 thật tăng từ **55.8 → 59.9** (`car` tăng 62.5 → 69.4, `person` tăng nhẹ 49.1 → 50.3).
   - *Quyết định:* Thử giảm lượng ảnh mô phỏng xuống `100` ở `thu2` để xem tỉ lệ thật/synth cân bằng hơn có giảm nhiễu domain gap không.
2. **`thu2` (`real: 1`, `synth.count: 100`, 400 bước):**
   - *Giả thuyết:* Giảm synth từ 200 xuống 100 giúp ảnh thật không bị lấn át.
   - *Kết quả:* AP50 thật tăng lên **62.0** (`person` tăng 50.3 → 55.0, Precision đạt 84.2).
   - *Quyết định:* Giữ mốc `200` synth làm đối chứng để đo riêng tác động của augmentation đơn giản ở `thu3`.
3. **`thu3` (`real: 1`, `synth.count: 200`, `augment: {fliplr: 0.5, hsv_v: 0.3}`):**
   - *Giả thuyết:* Lật ngang và biến thiên độ sáng giúp model chịu được góc nhìn đối xứng và ánh sáng thay đổi.
   - *Kết quả:* AP50 thật đạt **58.5** (`car` tăng lên 70.6 nhưng `person` giảm xuống 46.5).
   - *Quyết định:* Thử augmentation nâng cao tập trung vào `person` và chuyển phong cách ở `thu4`.
4. **`thu4` (`real: 1`, `synth.count: 200`, `mosaic: 0.5`, `offline: {copies: 1, apply_to: "synth", style: "fda", paste_person: 2}`):**
   - *Giả thuyết:* Dùng FDA chuyển phong cách màu synth sang ảnh thật và dán thêm `person` sẽ kéo AP50 lớp `person`.
   - *Kết quả:* AP50 thật giảm xuống **55.2**. Kiểm tra `results/thu4_augmented.jpg` và `results/thu4_batch.jpg` thấy `offline` tạo thêm 200 bản sao synth nâng tổng ảnh miền mô phỏng lên 400 so với chỉ 30 ảnh thật, làm phân bố train lệch mạnh về miền synth dù màu đã gần ảnh thật hơn.
   - *Quyết định:* Đảo hướng ở `thu5`: nhân bản ảnh thật (`real: 4`), chỉ áp dụng `offline` (`paste_person: 2`, `brightness: 0.15`) lên ảnh thật để tăng mẫu `person` thật, tăng `imgsz: 640`, `iterations: 800` và mở khóa toàn bộ backbone (`freeze: 0`).
5. **`thu5` (`real: 4`, `synth.count: 200`, `imgsz: 640`, `iterations: 800`, `freeze: 0`, `offline` lên `real` + `mosaic: 0.7`, `scale: 0.3`):**
   - *Kết quả:* AP50 thật tăng vọt lên **69.2**, trong đó `person` nhảy từ **49.1 → 68.4** (+19.3 điểm). Kiểm tra `results/thu5_augmented.jpg`, `results/thu5_batch.jpg` và `results/thu5_misses.jpg` cho thấy người được dán có kích thước tự nhiên, box khớp sát vật thể và các ca bỏ sót người ở xa giảm rõ rệt.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 55.8 | 62.5 | 49.1 | 52.1 | 76.0 | 89.3 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 32.2 | 38.9 | 25.6 | 24.0 | 83.3 | 95.5 |
| thu5 | 120+200+30 | 800 | 640 | 0 | 69.2 | 70.1 | 68.4 | 57.5 | 79.2 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 62.0 | 68.9 | 55.0 | 54.8 | 84.2 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 59.9 | 69.4 | 50.3 | 50.0 | 81.1 | 99.8 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 58.5 | 70.6 | 46.5 | 52.7 | 71.3 | 99.8 |
| thu4 | 30+200+200 | 400 | 480 | 10 | 55.2 | 65.8 | 44.7 | 47.3 | 76.7 | 99.8 |

Cấu hình đã chọn: **`thu5`** (đạt **69.2** AP50 trên 24 ảnh thật, cải thiện **+13.4 điểm AP50** so với baseline `real_only` là **55.8**, đặc biệt lớp `person` tăng từ 49.1 lên 68.4).

Giới hạn của bằng chứng: việc dùng chung một tập `test_real` gồm 24 ảnh để so sánh và lựa chọn cấu hình qua nhiều lượt thử nghiệm có thể dẫn đến overfitting gián tiếp lên tập test (selection bias khi người thử điều chỉnh siêu tham số dựa trên điểm số của chính tập này). Bên cạnh đó, cỡ mẫu 24 ảnh thật khá nhỏ nên chênh lệch vài điểm AP50 vẫn chịu ảnh hưởng của phương sai lấy mẫu và seed ngẫu nhiên.
