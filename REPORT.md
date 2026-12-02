# Báo cáo Day 18

Mã số: 2A202603129
Link fork GitHub: https://github.com/HawDinh/K5-L2-DAY18-DinhHuuMinh-2A202603129-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU CUDA (device `0` trong JSON kết quả; không lưu tên card).

## 1. Dữ liệu và rà nhãn

Dữ liệu gồm 30 ảnh thật để train, 24 ảnh thật để so cấu hình, 448 ảnh synthetic có thể chọn để train và 24 ảnh synthetic để đánh giá. Hai lớp là `person` và `car`. Hai tập ảnh thật đã được rà trên công cụ offline và lưu trong `results/test_labels.xml`, `results/train_labels.xml`. Số liệu từ lệnh `labels` như sau:

| Tập | Ảnh | Giữ nguyên | Chỉnh | Thêm | Xóa | car sau rà | person sau rà |
|---|---:|---:|---:|---:|---:|---:|---:|
| test_real | 24 | 140 | 0 | 2 | 3 | 109 | 33 |
| real_train | 30 | 158 | 0 | 5 | 19 | 149 | 14 |

Đối chiếu XML trước và sau cho thấy `r045.jpg` đã bỏ box `car` ở dải sát đáy ảnh, nơi nhãn sơ bộ bao vào phần đầu xe chở camera. Ở `r047.jpg`, hai box tại đáy ảnh cũng bị xóa. Ngược lại, `r025.jpg` được thêm một box `person`; `r058.jpg` có thay đổi các box người và loại bỏ box xe ở đáy ảnh. Các ví dụ này minh họa cả lỗi gán thừa lẫn bỏ sót của nhãn sơ bộ.

Trường hợp cần cân nhắc là những người nhỏ, đứng sát nhau và bị che trong `r058.jpg`: cần tách từng người theo phần nhìn thấy, đồng thời phân biệt người đứng với người đang đi xe. Những vật thể rất nhỏ ở xa cũng khó xác định ranh giới. Cột “chỉnh” được giữ đúng theo thống kê của công cụ; thay đổi không ghép được với box cũ theo tiêu chí của script có thể được tính thành thêm và xóa thay vì chỉnh.

Hai ảnh tổng hợp là [test_labels.jpg](results/test_labels.jpg) và [train_labels.jpg](results/train_labels.jpg). Dữ liệu YOLO đã xuất đủ 24 cặp ảnh/nhãn test và 30 cặp ảnh/nhãn train, khớp XML. Tất cả các lượt dùng cùng bộ nhãn đã chốt. Danh sách train không chứa ảnh `test_real`; không thêm ảnh thật ngoài dữ liệu lớp, không dùng ảnh test làm tham chiếu màu hoặc vật thể dán.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 62.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 61.0 | 62.0 | 60.1 | 94.4 |
| synth_only | 33.4 | 38.0 | 28.7 | 95.5 |

Hai baseline dùng YOLO26n, seed 0, `iterations=400`, `imgsz=480`, `freeze=10` và không augmentation. `real_only` dùng 30 ảnh thật, còn `synth_only` dùng 448 ảnh mô phỏng. Trên ảnh thật, `synth_only` thấp hơn `real_only` 27.6 điểm AP50. Domain gap theo yêu cầu được tính trong chính lượt `synth_only`: 95.5 − 33.4 = 62.1 điểm AP50. Đây là chênh lệch giữa hai tập đánh giá của một model, khác với chênh lệch giữa hai baseline trên ảnh thật.

Trong [synth_only_misses.jpg](results/synth_only_misses.jpg), `r028.jpg` có nhiều box đỏ, gồm xe ở xa và cả xe lớn ở mép phải, cho thấy model vẫn bỏ sót nhiều vật thể thật ở ngưỡng tin cậy 0.25 và IoU 0.5. Trong ảnh batch synthetic, nhiều cảnh có xe buýt, người phía trước xe, ánh sáng đêm hoặc đường ướt. Ảnh thật có bóng cây, ngược sáng, hàng xe đỗ và nhiều vật thể nhỏ hoặc che nhau. Khác biệt về ánh sáng, bối cảnh và phân bố vật thể có thể góp phần tạo domain gap; thí nghiệm này chưa tách riêng tác động của từng yếu tố.

AP50 dùng thang 0–100 và cách tính trong script lab. Recall và precision dùng ngưỡng tin cậy 0.25. Số liệu lấy từ `compare` và đã được tính lại từ dự đoán lưu trên hai tập đánh giá để đối chiếu.

## 3. Quá trình thử nghiệm

Bốn cấu hình được chuẩn bị trước rồi chạy tuần tự trên Colab. Mỗi lượt dùng seed 0, 400 bước mục tiêu, `imgsz=480`, `freeze=10`, một lần lặp 30 ảnh thật và không tạo ảnh augmentation offline. Mỗi bước thay đổi một yếu tố so với cấu hình đối chiếu. Các quyết định trong bảng là diễn giải sau khi có kết quả, không phải bằng chứng về việc lựa chọn thích nghi lượt tiếp theo ngay trong quá trình train.

| Lượt | Đối chiếu | Giả thuyết và thay đổi | AP50 thật | Chênh so với đối chiếu | Nhận xét và quyết định từ kết quả |
|---|---|---|---:|---:|---|
| thu1 | real_only | Thêm 200 ảnh synthetic để tăng đa dạng dữ liệu, không augmentation. | 60.4 | −0.6 | Chưa cải thiện; cần đối chiếu lượng synthetic thấp hơn. |
| thu2 | thu1 | Giảm synthetic từ 200 xuống 100 để hạn chế ảnh hưởng domain gap. | 60.5 | +0.1 | Chênh rất nhỏ, chưa đủ khẳng định có ích; dùng mức 100 làm mốc thử augmentation. |
| thu3 | thu2 | Giữ 100 synthetic, thêm `fliplr=0.5` để tăng đa dạng hướng quan sát. | 64.8 | +4.3 | Cao nhất trong nhóm; giữ cấu hình làm lựa chọn cuối. |
| thu4 | thu3 | Giữ lật ngang, thêm `mosaic=0.5`, kỳ vọng hỗ trợ vật thể nhỏ. | 64.5 | −0.3 | Chưa có lợi ích thêm; không chọn mosaic trong cấu hình cuối. |

Không dùng bộ lọc ngày/đêm, mưa, sương, số vật thể hay file `synth.exclude`; script chọn 200 hoặc 100 ảnh từ toàn bộ 448 ảnh theo seed 0. Với cùng seed và điều kiện lọc, nhóm 100 ảnh là tập con của nhóm 200 ảnh. `thu2`, `thu3`, `thu4` dùng cùng 100 ảnh synthetic nên so augmentation không đồng thời thay nhóm ảnh đầu vào. Danh sách nằm trong `datasets/<tên>/train.txt`. Đây là chọn theo số lượng và seed, chưa phải thử nghiệm lọc chất lượng ảnh bằng mắt.

Trong [thu3_batch.jpg](results/thu3_batch.jpg), ảnh thật và mô phỏng cùng xuất hiện; xe và người vẫn nhận ra, các box bám vào vật thể ở những ô hiển thị. Lật ngang đổi hướng cảnh và chữ trên xe nhưng giữ quan hệ giữa box với vật thể. Trong [thu4_batch.jpg](results/thu4_batch.jpg), có đường ghép mosaic và vật thể bị cắt tại biên; các box hiển thị vẫn đi theo phần vật thể được giữ lại. Cảnh ghép đa dạng hơn nhưng có ranh giới ảnh thiếu tự nhiên. Nhận xét này chỉ dựa trên batch minh họa, không đại diện mọi batch. Vì `offline={}`, không có `*_augmented.jpg`, không dùng copy-paste hay đổi phong cách.

`iterations=400` là ngân sách mục tiêu; script quy đổi thành số epoch nguyên nên không bảo đảm số bước thực tế bằng nhau tuyệt đối khi số ảnh khác nhau. `real_only` chạy 100 epoch, `synth_only` 8 epoch, `thu1` 14 epoch; các lượt trộn 100 synthetic chạy 24 epoch. Mosaic bị tắt trong những epoch cuối theo `close_mosaic`, nên xác suất 0.5 không áp dụng xuyên suốt lượt `thu4`. Không sửa `scripts/augment.py`, `scripts/lab.py`, hai cấu hình baseline hoặc nhãn simulator.

## 4. Kết quả và kết luận

Bảng sau lấy từ `python scripts/lab.py compare`. Cột Thật+Synth+Aug đếm ảnh thật, ảnh synthetic gốc và ảnh tạo thêm offline; augmentation lúc train không được cộng vào cột Aug.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 61.0 | 62.0 | 60.1 | 56.3 | 77.7 | 94.4 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.4 | 38.0 | 28.7 | 24.6 | 83.3 | 95.5 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 64.8 | 66.1 | 63.4 | 54.9 | 78.0 | 97.7 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 64.5 | 66.0 | 62.9 | 55.6 | 79.0 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 60.5 | 66.7 | 54.4 | 52.1 | 79.6 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 60.4 | 68.2 | 52.5 | 50.7 | 82.8 | 99.8 |

Cấu hình được chọn là **thu3**, lưu tại `experiments/thu3.json`: 30 ảnh thật, 100 ảnh synthetic, `fliplr=0.5`, không augmentation offline, seed 0, 400 bước mục tiêu, `imgsz=480`, `freeze=10`. AP50 thật đạt 64.8, tăng **3.8 điểm AP50** so với `real_only` (61.0). AP50 car tăng từ 62.0 lên 66.1, person tăng từ 60.1 lên 63.4. Tuy nhiên, recall tại ngưỡng 0.25 giảm từ 56.3 xuống 54.9, còn precision tăng nhẹ từ 77.7 lên 78.0. Vì vậy, tăng AP50 không có nghĩa giảm mọi lỗi bỏ sót ở ngưỡng vận hành này.

So [thu3_misses.jpg](results/thu3_misses.jpg) với ảnh lỗi `synth_only`, `r028.jpg` đã có thêm các box xanh nhưng vẫn còn nhiều xe nhỏ bị bỏ sót. Trộn synthetic không augmentation (`thu1`, `thu2`) chưa vượt baseline; thêm lật ngang trong `thu3` cải thiện hơn trong các lượt đã chạy. Mosaic ở `thu4` chưa tăng AP50 so với `thu3`; chênh 0.3 điểm quá nhỏ để kết luận mosaic nói chung có hại.

Giới hạn chính là dùng chung 24 ảnh thật để so nhiều cấu hình và chọn cấu hình cuối, nên điểm cao nhất có thể lạc quan trên tập này. Mỗi cấu hình chỉ chạy một seed; số box hai lớp không cân bằng và mẫu ảnh thật nhỏ. Chưa có độ lệch qua nhiều lần chạy hoặc kết quả trên tập độc lập của Coach. AP50 synthetic rất cao cũng không bảo đảm chất lượng trên ảnh thật. Nếu có thêm thời gian, cần thử nhiều seed và đánh giá cấu hình đã chốt trên tập độc lập để kiểm tra mức tăng có ổn định hay không.

Trong bài report, AI hỗ trợ tổng hợp số liệu và soạn báo cáo. Người thực hiện đã kiểm tra, chỉnh sửa và xác nhận nội dung dựa trên kết quả thực nghiệm của mình.
