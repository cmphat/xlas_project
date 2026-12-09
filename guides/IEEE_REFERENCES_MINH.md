# DANH MỤC TÀI LIỆU THAM KHẢO CHUẨN IEEE & PSEUDO-CODE (TIÊU CHÍ 3.3 & 3.4 — MINH)

## 1. Danh mục Tài liệu tham khảo chuẩn IEEE (14 tài liệu cốt lõi)

[1] Bộ Giao thông Vận tải Việt Nam, *Quy chuẩn kỹ thuật quốc gia về báo hiệu đường bộ (QCVN 41:2019/BGTVT)*, Hà Nội, Việt Nam, 2019.

[2] R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. New York, NY, USA: Pearson, 2018.

[3] N. Dalal and B. Triggs, "Histograms of oriented gradients for human detection," in *Proc. IEEE Comput. Soc. Conf. Comput. Vis. Pattern Recognit. (CVPR)*, San Diego, CA, USA, Jun. 2005, vol. 1, pp. 886–893, doi: 10.1109/CVPR.2005.177.

[4] K. Zuiderveld, "Contrast limited adaptive histogram equalization," in *Graphics Gems IV*, P. S. Heckbert, Ed. San Diego, CA, USA: Academic Press, 1994, pp. 474–485.

[5] C. Tomasi and R. Manduchi, "Bilateral filtering for gray and color images," in *Proc. 6th IEEE Int. Conf. Comput. Vis. (ICCV)*, Bombay, India, Jan. 1998, pp. 839–846, doi: 10.1109/ICCV.1998.710815.

[6] G. D. Finlayson and E. Trezzi, "Shades of gray and colour constancy," in *Proc. IS&T/SID 12th Color Imaging Conf.*, Scottsdale, AZ, USA, Nov. 2004, pp. 37–41.

[7] C. Cortes and V. Vapnik, "Support-vector networks," *Mach. Learn.*, vol. 20, no. 3, pp. 273–297, Sep. 1995, doi: 10.1007/BF00994018.

[8] J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel, "Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition," *Neural Netw.*, vol. 32, pp. 323–332, Aug. 2012, doi: 10.1016/j.neunet.2012.02.016.

[9] A. Mogelmose, M. M. Trivedi, and T. B. Moeslund, "Vision-based traffic sign detection and analysis for intelligent driver assistance systems: Perspectives and survey," *IEEE Trans. Intell. Transp. Syst.*, vol. 13, no. 4, pp. 1484–1497, Dec. 2012, doi: 10.1109/TITS.2012.2209421.

[10] S. Maldonado-Bascon, S. Lafuente-Arroyo, P. Gil-Jimenez, H. Gomez-Moreno, and F. Lopez-Ferreras, "Road-sign detection and recognition based on support vector machines," *IEEE Trans. Intell. Transp. Syst.*, vol. 8, no. 2, pp. 264–278, Jun. 2007, doi: 10.1109/TITS.2007.895311.

[11] H. Fleyeh, "Color detection and segmentation for road and traffic signs," in *Proc. IEEE Conf. Cybern. Intell. Syst.*, Singapore, Dec. 2004, pp. 809–814.

[12] S. Lazebnik, C. Schmid, and J. Ponce, "Beyond bags of features: Spatial pyramid matching for recognizing natural scene categories," in *Proc. IEEE Comput. Soc. Conf. Comput. Vis. Pattern Recognit. (CVPR)*, New York, NY, USA, Jun. 2006, vol. 2, pp. 2169–2178.

[13] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Salt Lake City, UT, USA, Jun. 2018, pp. 4510–4520.

[14] T.-F. Wu, C.-J. Lin, and R. C. Weng, "Probability estimates for multi-class classification by pairwise coupling," *J. Mach. Learn. Res.*, vol. 5, pp. 975–1005, Aug. 2004.

---

## 2. Pseudo-code Giải thuật Đưa vào Chương 4 Báo cáo (Tiêu chí 3.3)

### Giải thuật 1: Chuẩn hóa Màu Shades-of-Gray, CLAHE trên CIE-LAB & Bản đồ Chất liệu Phản quang
```text
Algorithm 1: Photometric Conditioning & Retroreflective Surface Scoring
Input:  Ảnh đầu vào RGB I kích thước H x W x 3, chuẩn Minkowski p = 6, clip_limit = 2.2
Output: Ảnh chuẩn hóa I_cond, Bản đồ điểm chất liệu phản quang M in [0, 1]^(H x W)

1. Chuẩn hóa I về miền thực [0, 1]; lọc tập điểm ảnh không bão hòa S = {x | max_c I_c(x) < 0.96}
2. Ước lượng nguồn sáng theo chuẩn Shades-of-Gray [6]:
       e_c <- ( (1 / |S|) * sum_{x in S} (I_c(x))^p )^(1/p),  với c in {R, G, B}
3. Tính hệ số cân bằng trắng g_c = clip( mean(e) / e_c, 0.72, 1.38 ) và cập nhật I_wb <- clip(g * I)
4. Khử nhiễu bảo toàn biên bằng Bilateral Filter [5]: I_den <- Bilateral(I_wb, d=5, sigma_c=45, sigma_s=45)
5. Chuyển I_den sang không gian CIE-LAB (L*, a*, b*); áp dụng CLAHE [4] chỉ trên kênh độ sáng L*:
       L*_enh <- CLAHE(L*, clip_limit=2.2, grid=8x8); chuyển ngược (L*_enh, a*, b*) -> I_clahe
6. Khôi phục chi tiết tần số cao bằng Noise-gated Unsharp Masking -> thu được I_cond
7. Tính độ tinh khiết sắc độ QCVN C(x) từ độ lớn chroma sqrt((a*-128)^2 + (b*-128)^2) và kênh S, V (HSV)
8. Tính năng lượng biên bậc thang R(x) bằng toán tử Scharr và độ phẳng bề mặt F(x) = 1 - Roughness_Laplacian(x)
9. Hợp nhất điểm chất liệu: M(x) <- (0.52*C(x) + 0.30*R(x) + 0.18*F(x)) * Gate_QCVN(x)
10. Return I_cond, M
```

### Giải thuật 2: Trích xuất Đặc trưng Đa tỉ lệ HOG + Phổ màu Đồng tâm & Phân loại RBF-SVM
```text
Algorithm 2: Concentric Spatial-Chromatic & Multi-Scale HOG Classification
Input:  Ảnh vùng ứng viên biển báo C_crop, mô hình RBF-SVM đã huấn luyện
Output: Nhãn lớp biển báo y_hat, mã QCVN, độ tin cậy P(y_hat | C_crop)

1. Resize bảo toàn tỉ lệ hình học (Letterbox + Reflect Padding) C_crop về kích thước 64 x 64
2. Chuẩn hóa màu Shades-of-Gray + CLAHE cục bộ (4x4) + tăng nét -> C_64
3. Tính vector HOG toàn cục f_hog_global trên ảnh xám 64x64 (cell 8x8, block 16x16, 9 hướng [3])
4. Cắt vùng tâm ký hiệu [10:54, 10:54] -> resize 32x32 -> tính HOG chi tiết f_hog_fine (cell 4x4, 9 hướng)
5. Khởi tạo 2 mặt nạ hình vành khăn đồng tâm loại bỏ 4 góc nhiễu nền:
       Mask_Core = { (u,v) | r(u,v) <= 0.56 },   Mask_Rim = { (u,v) | 0.52 < r(u,v) <= 0.96 }
6. Trên từng vùng z in {Mask_Core, Mask_Rim}, tính Histogram chuẩn hóa L2 của (H,S), (V) và (a*,b*) -> f_color
7. Nối vector đặc trưng tổng hợp: f <- [ f_hog_global || f_hog_fine || f_color ]
8. Chuẩn hóa Z-score f_std = (f - mu) / sigma và tính xác suất hậu nghiệm qua RBF-SVM [7], [14]
9. Return y_hat = argmax_k P_k, độ tin cậy max_k P_k và danh sách Top-K
```
