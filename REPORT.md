# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202604055 (Phạm Quang Huy)
Link fork GitHub: https://github.com/feedfoot/K5-L2L3-Lab-Day18-PhamQuangHuy-2A202604055-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Kaggle, GPU (thiết bị 0), seed 0

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Mình rà từng ảnh của hai tập ảnh thật bằng công cụ trong `offline/`. Tập `test_real` (24 ảnh) cuối cùng có 105 car và 24 person: so với nhãn YOLO26x gán sẵn, mình giữ nguyên 116 box, chỉnh 6, thêm 7 và xóa 21. Tập `real_train` (30 ảnh) có 147 car và 16 person: giữ nguyên 145 box, chỉnh 4, thêm 14 và xóa 28. Số box xóa lớn cho thấy model gán sẵn hay gán thừa, nên mình xóa các box vật nhỏ hơn khoảng 12×12 pixel, xe buýt và người đang đi xe theo quy tắc nhãn. Lỗi gán nhãn lặp lại nhiều nhất ở tập train là model coi mui xe và taplô của chính xe quay phim, nằm ở dải dưới cùng ảnh, là một `car`: các ảnh `r047`, `r050`, `r053`, `r054`, `r058` đều có hai box `car` rộng khoảng 250 pixel ở sát đáy ảnh, và mình xóa hết vì đây không phải xe khác trên đường. Trường hợp khó quyết định nhất là `r058`: xe BMW phía trước rõ ràng nên giữ, nhưng bên lề phải có một nhóm người nhỏ, đứng sát nhau và che nhau gần cột đèn, nhãn gán sẵn chỉ có một box người rất nhỏ. Mình thêm 5 box `person` cho từng người nhìn thấy được và xóa box nhỏ không khớp, vì người ở xa vẫn thuộc lớp cần phát hiện dù chỉ cao khoảng 20 đến 30 pixel. Ở tập test, `r011` và `r027` cũng cần thêm người và xe bị bỏ sót, còn `r014` và `r019` có box vật quá nhỏ hoặc cắt mép ảnh nên mình xóa.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 65.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 47.6 | 62.9 | 32.3 | 80.9 |
| synth_only | 30.1 | 39.1 | 21.0 | 95.5 |

Model chỉ học từ 448 ảnh mô phỏng đạt 95.5 AP50 trên ảnh mô phỏng nhưng chỉ 30.1 trên ảnh thật, tức là domain gap là 65.4 điểm (95.5 − 30.1). Trong `results/synth_only_misses.jpg`, các ảnh như `r026` và `r020` có nhiều khung đỏ (vật bị bỏ sót): rất nhiều xe đỗ nhỏ ở xa dọc đường và xe lớn sát mép ảnh. Khác biệt rõ giữa hai nguồn ảnh là ảnh thật có cảnh đông xe đỗ san sát, nhiều xe nhỏ ở xa với ánh sáng và bóng cây phức tạp, còn ảnh CARLA thường chỉ có vài vật thể lớn, rõ trên nền đường sạch. Vì vậy model synth_only chỉ tìm được những xe lớn, nổi bật trong ảnh thật (khung xanh) và bỏ sót phần còn lại; recall chỉ đạt 25.6.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tất cả lượt dùng 400 bước, `imgsz` 480, `freeze` 10, seed 0, cùng bộ nhãn đã rà. Mình không lọc theo điều kiện (đêm, mưa, sương) mà chỉ đổi số ảnh mô phỏng được lấy.

- **thu1** (30 thật + 200 synth). Giả thuyết: thêm synth giúp model thấy nhiều xe và người hơn nên AP50 thật tăng. Kết quả: 54.6, hơn real_only 7.0 điểm (car 68.5, person 40.7). Mình giữ làm nền cho các lượt sau.
- **thu2** (30 thật + 100 synth). Giả thuyết: ít synth hơn vẫn đủ giữ hoặc tăng AP50. Kết quả: 44.5, thấp hơn thu1 10.1 điểm và thấp hơn real_only 3.1 điểm, chủ yếu do person tụt xuống 24.6. Có thể do 100 ảnh chứa ít người hơn, hoặc nhóm ảnh được chọn khác đi khi đổi số lượng. Quyết định: dùng 200 synth.
- **thu3** (thu1 + `fliplr` 0.5). Giả thuyết: lật ngang là augmentation đơn giản có thể tăng tính đa dạng. Kết quả: 51.0, giảm 3.6 điểm so với thu1 và precision giảm 6.7 điểm. Trong `results/thu3_batch.jpg`, chữ CARLA trên xe buýt hiện ngược và box vẫn bám đúng người và xe, nên phép lật hoạt động đúng; không thấy lợi ích rõ ràng. Quyết định: không gộp `fliplr` vào cấu hình chọn.
- **thu4** (thu1 + dán vật thể, 30 bản sao từ ảnh thật, `paste_car` 2, `paste_person` 2). Giả thuyết: dán thêm người và xe vào ảnh thật làm tăng số người cho lớp person đang yếu. Kết quả: 52.5, thấp hơn thu1 2.1 điểm, nhưng recall tăng từ 55.0 lên 62.0 trong khi precision giảm xuống 72.1. Trong `results/thu4_augmented.jpg`, vật dán (người áo cam, xe sedan tối) có màu và độ nét khác nền ảnh thật nên còn nhận ra là dán và vị trí đôi khi lạ; model tìm được nhiều vật hơn nhưng báo nhầm nhiều hơn.
- **thu5** (thu1 + `mosaic` 1 và `mixup` 0.2). Giả thuyết: ghép ảnh giúp model quen nhiều bối cảnh hơn. Kết quả: 52.5, thấp hơn thu1 2.1 điểm; car tăng nhẹ lên 69.2 nhưng person giảm xuống 35.9. Trong `results/thu5_batch.jpg`, ảnh ghép cắt xe buýt và người thành nhiều mảnh, và có ảnh mixup chồng mờ hai cảnh, nên vật thể và box nhỏ khó nhận ra hơn.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 47.6 | 62.9 | 32.3 | 58.1 | 72.1 | 80.9 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 30.1 | 39.1 | 21.0 | 25.6 | 78.6 | 95.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 54.6 | 68.5 | 40.7 | 55.0 | 78.9 | 99.8 |
| thu4 | 30+200+30 | 400 | 480 | 10 | 52.5 | 68.5 | 36.6 | 62.0 | 72.1 | 99.6 |
| thu5 | 30+200+0 | 400 | 480 | 10 | 52.5 | 69.2 | 35.9 | 54.3 | 76.1 | 99.8 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 51.0 | 66.2 | 35.9 | 54.3 | 72.2 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 44.5 | 64.5 | 24.6 | 53.5 | 71.9 | 99.8 |

Cấu hình đã chọn là `thu1`: 30 ảnh thật cộng 200 ảnh mô phỏng, không augmentation thêm, đạt 54.6 AP50 trên 24 ảnh thật, hơn `real_only` 7.0 điểm. Cả ba augmentation (lật ngang, dán vật thể, mosaic với mixup) đều không vượt thu1 trên tập này. Giới hạn của bằng chứng: mình chọn cấu hình trên chính 24 ảnh thật (chỉ 24 người) nên số liệu có thể bị chọn lọc theo tập này, mỗi cấu hình chỉ chạy một seed, và chênh lệch vài điểm (như thu3, thu4, thu5 so với thu1) có thể chỉ là nhiễu. Ngoài ra thu2 đổi cả số lượng lẫn nhóm ảnh synth được chọn nên chưa tách riêng được tác động của số lượng.
