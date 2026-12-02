# Báo cáo Day 18

Mã số: 2A202603210
Link fork GitHub: https://github.com/nminnnnn/K5-L2-Lab-Day18-NguyenNhatMinh-2A202603210-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Windows local, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB), Ultralytics 8.4.214.

## 1. Dữ liệu và rà nhãn

Đã đối chiếu nhãn sơ bộ với 24 ảnh thật để đánh giá và 30 ảnh thật để train. Bảng ghi số box theo cách ghép của lệnh `labels`.

| Tập | Giữ | Chỉnh | Thêm | Xóa | car sau rà | person sau rà |
|---|---:|---:|---:|---:|---:|---:|
| test_real | 126 | 4 | 1 | 13 | 106 | 25 |
| real_train | 145 | 1 | 4 | 31 | 137 | 13 |

So với bản nộp trước, lần rà thứ hai thay đổi 5/24 ảnh test. Ba khung `person` được bỏ ở `r014.jpg`, `r018.jpg` và `r029.jpg`. Hai khung `car` được chỉnh ở `r012.jpg` và `r027.jpg`. Tập test giảm từ 134 xuống 131 box. Các cột giữ, chỉnh, thêm và xóa trong bảng dùng nhãn sơ bộ của lớp làm mốc.

Ở `r047.jpg`, hai khung ở mép dưới cùng khoanh nắp ca-pô xe gắn camera. Cùng kiểu lỗi xuất hiện trong `r053.jpg`; cả hai ảnh đều cần bỏ các khung này. Ở `r024.jpg`, mặt của hai người qua đường đã được che bằng ô xám. Mép trên của hai box cũ chỉ tới vai nên đã được kéo lên theo vị trí đầu. Trong `r058.jpg`, nhóm người bên phải giao lộ nằm gần nhau; ảnh được xem thêm ở vùng phóng cắt trước khi tách box cho hai người bị bỏ sót.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 69.0

Để đo riêng ảnh hưởng của lần rà nhãn, giữ nguyên các dự đoán đã lưu từ bản nộp trước và chấm chúng theo hai bộ nhãn test. AP50 thật của `real_only` chuyển từ 48.5 xuống 41.4, của `synth_only` từ 30.1 xuống 28.0 và của `mix120_640` từ 68.3 xuống 62.6. Riêng với `mix120_640`, AP50 người giảm từ 62.9 xuống 50.5, còn AP50 xe tăng từ 73.7 lên 74.7.

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 41.4 | 63.1 | 19.7 | 74.3 |
| synth_only | 28.0 | 42.6 | 13.3 | 97.0 |

Với cùng trọng số cuối của `synth_only`, chuyển từ 24 ảnh CARLA sang 24 ảnh đường thật làm AP50 giảm từ 97.0 xuống 28.0. Ở `r011.jpg`, xe trắng ngay trước camera được phát hiện, còn xe tải bên trái và những người dưới bóng cây bên phải bị bỏ sót ở ngưỡng tin cậy 0.25. Trong batch CARLA, nhiều người đứng riêng giữa lòng đường, phía sau là mặt đường hoặc thân xe buýt khá đồng màu. Trên ảnh thật này, người đi bộ đứng sát cây và các xe đỗ, tạo nền khó phân biệt hơn. Đây là một khả năng giải thích; hai baseline chưa tách riêng được ảnh hưởng của nền, kích thước và ánh sáng. [Ảnh bỏ sót](results/synth_only_misses.jpg) · [Batch CARLA](results/synth_only_batch.jpg)

## 3. Quá trình thử nghiệm

Tập train thật chỉ có 13 box người. Để bổ sung ví dụ cho lớp này, các lượt trộn lấy cảnh CARLA ban ngày có ít nhất một người (`night=0`, `min_person=1`). Có 224/448 ảnh đạt điều kiện. Giữ seed 0 để 60 ảnh ở lượt nhỏ nằm trong 120 ảnh ở lượt lớn. Mỗi lượt trộn dùng đủ 30 ảnh train thật, mục tiêu 400 bước và đóng băng 10 tầng đầu. Bốn lượt đầu dùng kích thước 480.

- **mix120**. Thêm 120 cảnh đã lọc nâng AP50 người từ 19.7 lên 35.7 và AP50 chung từ 41.4 lên 52.8. Vì ảnh mô phỏng chiếm 80% danh sách train, lượt tiếp theo giảm số ảnh này còn 60 để đo ảnh hưởng của tỉ lệ trộn.
- **mix60**. Khi giảm lượng synthetic một nửa, AP50 người tăng nhẹ lên 37.1 nhưng AP50 xe giảm từ 69.8 xuống 60.1, kéo AP50 chung xuống 48.6. Giữ nguyên danh sách 90 ảnh này làm mốc để kiểm tra augmentation.
- **mix60_flip**. Lật ngang với xác suất 0.5 nhằm tạo thêm hướng xuất hiện của người và xe. Trong batch, box người vẫn bám theo người đứng trước xe buýt, còn box xe vẫn ôm sát xe gần camera. AP50 xe tăng lên 68.7 nhưng AP50 người giảm xuống 18.2, đưa điểm chung về 43.5. Lượt kế tiếp giữ phép lật và chỉ thêm mosaic để đo phần thay đổi do ghép cảnh. [Batch lật ngang](results/mix60_flip_batch.jpg)

- **mix60_mosaic**. Thêm `mosaic=0.5` với giả thuyết ghép nhiều cảnh sẽ giúp mô hình nhận người trong nhiều bố cục hơn. Ở ô giữa batch, đường ghép nằm sát bên phải cảnh phố; các khung xanh vẫn bao quanh người, nhưng một số vùng ảnh chỉ còn một dải hẹp. AP50 người phục hồi từ 18.2 lên 34.5, AP50 chung đạt 51.0. Điểm vẫn thấp hơn 52.8 của `mix120`, nên lượt cuối quay về cấu hình đó. [Batch mosaic](results/mix60_mosaic_batch.jpg)

- **mix120_640**. Giữ đúng danh sách ảnh của `mix120` và tăng kích thước đầu vào từ 480 lên 640 cho cả train và suy luận, với giả thuyết người và xe nhỏ sẽ dễ phát hiện hơn. Trên 97 box thật có diện tích dưới 1.024 pixel vuông trong ảnh gốc, số box được phát hiện tăng từ 46 lên 60 (cùng lớp, ghép một-một, IoU ≥ 0.5, confidence ≥ 0.25). AP50 chung tăng 9.8 điểm và AP50 người tăng 14.8 điểm, nên chọn lượt này.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước mục tiêu | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 41.4 | 63.1 | 19.7 | 53.4 | 74.5 | 74.3 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 28.0 | 42.6 | 13.3 | 26.7 | 79.5 | 97.0 |
| mix120_640 | 30+120+0 | 400 | 640 | 10 | 62.6 | 74.7 | 50.5 | 67.2 | 80.7 | 99.7 |
| mix120 | 30+120+0 | 400 | 480 | 10 | 52.8 | 69.8 | 35.7 | 59.5 | 74.3 | 97.7 |
| mix60_mosaic | 30+60+0 | 400 | 480 | 10 | 51.0 | 67.4 | 34.5 | 55.0 | 75.0 | 100.0 |
| mix60 | 30+60+0 | 400 | 480 | 10 | 48.6 | 60.1 | 37.1 | 50.4 | 75.0 | 100.0 |
| mix60_flip | 30+60+0 | 400 | 480 | 10 | 43.5 | 68.7 | 18.2 | 52.7 | 71.1 | 100.0 |

Chọn **mix120_640**. Trên 24 ảnh thật, cấu hình này đạt 62.6 AP50, cao hơn `real_only` **21.2 điểm**. Mức tăng lớn hơn ở người (+30.8) so với xe (+11.6). Theo rubric, mốc đủ 5 điểm là tăng ít nhất 15 điểm AP50 so với `real_only` trên tập chấm riêng của Coach, nếu Coach áp dụng tiêu chí này. Tập so sánh công khai chỉ có 25 box người và đã được dùng để chọn trong bảy cấu hình. Cả bảy lượt cũng chỉ chạy với seed 0. Vì vậy mức tăng đo được có thể thay đổi khi đổi cảnh, đổi seed hoặc đánh giá trên tập riêng của Coach.
