import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt

# --- 1. Định nghĩa cấu trúc UnionFind và Thuật toán ---
class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n
        self.num_sets = n

    def find(self, i):
        if self.parent[i] == i:
            return i
        self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, i, j):
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            # Gộp cụm nhỏ vào cụm lớn để tối ưu cây
            if self.size[root_i] < self.size[root_j]:
                root_i, root_j = root_j, root_i
            self.parent[root_j] = root_i
            self.size[root_i] += self.size[root_j]
            self.num_sets -= 1
            return True
        return False

def thuc_hien_thuat_toan_strategy_2(duong_dan_file, buoc_nhay_r=200, r_toi_da=2000):
    """
    Hàm chạy thuật toán Strategy 2:
    - Đầu vào: Đường dẫn file dữ liệu, bước nhảy bán kính, bán kính tối đa.
    - Đầu ra: DataFrame chứa kết quả phân cụm.
    """
    print(f"--- Đang đọc dữ liệu từ: {duong_dan_file} ---")
    try:
        df = pd.read_csv(duong_dan_file, sep='\t')
    except:
        df = pd.read_csv(duong_dan_file, sep='\s+')

    # Lấy tọa độ X, Y
    toa_do = df[['NEAR_X', 'NEAR_Y']].values
    so_luong_diem = len(toa_do)
    
    # Tính ma trận khoảng cách giữa tất cả các cặp điểm
    print("Đang tính toán ma trận khoảng cách (vui lòng chờ)...")
    ma_tran_khoang_cach = squareform(pdist(toa_do))
    
    # Khởi tạo các biến cho thuật toán
    uf = UnionFind(so_luong_diem)
    ban_kinh = np.zeros(so_luong_diem)          # Bán kính hiện tại của mỗi điểm
    dang_hoat_dong = np.ones(so_luong_diem, dtype=bool) # Trạng thái: True = Đang mở rộng
    r_hien_tai = 0.0
    
    print("\n--- Bắt đầu vòng lặp phân cụm ---")
    
    # Vòng lặp chính: Tăng bán kính và kiểm tra
    while r_hien_tai < r_toi_da and uf.num_sets > 1:
        r_hien_tai += buoc_nhay_r
        
        # Cập nhật bán kính: Chỉ tăng cho các điểm đang "Hoạt động" (chưa gặp ai)
        ban_kinh[dang_hoat_dong] = r_hien_tai
        
        # --- BƯỚC 1: Kiểm tra Gặp nhau (Physical Meet) ---
        # Điều kiện: Khoảng cách <= Tổng bán kính (d_ij <= r_i + r_j)
        cot_r = ban_kinh.reshape(-1, 1)
        ma_tran_tong_r = cot_r + cot_r.T
        
        # Tìm các cặp điểm thỏa mãn điều kiện gặp nhau
        # (ma_tran_khoang_cach <= ma_tran_tong_r) trả về ma trận True/False
        mat_na_gap = (ma_tran_khoang_cach <= ma_tran_tong_r)
        hang, cot = np.where(mat_na_gap)
        
        cac_diem_da_gap = set()
        for i, j in zip(hang, cot):
            if i < j: # Chỉ xét 1 chiều để tránh lặp
                if uf.find(i) != uf.find(j):
                    uf.union(i, j)
                # Đánh dấu là điểm này đã có tương tác
                cac_diem_da_gap.add(i)
                cac_diem_da_gap.add(j)
        
        # Nếu điểm đã gặp ai đó, nó sẽ ngừng mở rộng (theo quy tắc bài báo)
        if cac_diem_da_gap:
            dang_hoat_dong[list(cac_diem_da_gap)] = False
            
        # --- BƯỚC 2: Hợp nhất cụm (Strategy 2 - Cluster Merging) ---
        # Điều kiện: Khoảng cách giữa 2 cụm <= 2 * r_hien_tai
        
        # Gom danh sách các điểm thuộc về từng cụm
        cac_cum = {}
        for i in range(so_luong_diem):
            goc = uf.find(i)
            if goc not in cac_cum: cac_cum[goc] = []
            cac_cum[goc].append(i)
            
        danh_sach_id_cum = list(cac_cum.keys())
        so_luong_cum = len(danh_sach_id_cum)
        nguong_hop_nhat = 2 * r_hien_tai
        
        if so_luong_cum > 1:
            # Duyệt qua từng cặp cụm để kiểm tra khoảng cách
            for chi_so_a in range(so_luong_cum):
                for chi_so_b in range(chi_so_a + 1, so_luong_cum):
                    id_a = danh_sach_id_cum[chi_so_a]
                    id_b = danh_sach_id_cum[chi_so_b]
                    
                    # Nếu 2 cụm này đã được gộp rồi thì bỏ qua
                    if uf.find(id_a) == uf.find(id_b): continue
                    
                    thanh_vien_a = cac_cum[id_a]
                    thanh_vien_b = cac_cum[id_b]
                    
                    # Tính khoảng cách ngắn nhất giữa 2 cụm (Single Linkage)
                    # Lấy ma trận con khoảng cách giữa các thành viên A và B
                    ma_tran_con = ma_tran_khoang_cach[np.ix_(thanh_vien_a, thanh_vien_b)]
                    khoang_cach_min = np.min(ma_tran_con)
                    
                    # Kiểm tra điều kiện hợp nhất
                    if khoang_cach_min <= nguong_hop_nhat:
                        uf.union(id_a, id_b)
        
        print(f"   -> Tại bán kính r={r_hien_tai:.1f}: Số lượng cụm còn lại = {uf.num_sets}")

    # Gán nhãn cụm cuối cùng vào dữ liệu
    df['Nhan_Cum'] = [uf.find(i) for i in range(so_luong_diem)]
    
    return df

# --- 2. Chạy chương trình và Vẽ biểu đồ ---
if __name__ == "__main__":
    file_dau_vao = 'Acute1_4_CanThoInput.txt'
    
    # Chạy thuật toán (bạn có thể thay đổi buoc_nhay_r để xem kết quả khác nhau)
    df_ket_qua = thuc_hien_thuat_toan_strategy_2(file_dau_vao, buoc_nhay_r=100, r_toi_da=1000)
    
    # Vẽ biểu đồ
    plt.figure(figsize=(10, 8))
    
    # Tạo màu sắc ngẫu nhiên cho các cụm
    cac_nhan = df_ket_qua['Nhan_Cum'].unique()
    anh_xa_mau = {nhan: i for i, nhan in enumerate(cac_nhan)}
    mau_cho_plot = df_ket_qua['Nhan_Cum'].map(anh_xa_mau)
    
    plt.scatter(df_ket_qua['NEAR_X'], df_ket_qua['NEAR_Y'], 
                c=mau_cho_plot, cmap='tab20', s=15, alpha=0.7)
    
    plt.title(f"Kết quả phân cụm Strategy 2 (Dữ liệu Cần Thơ)\nSố lượng cụm tìm thấy: {len(cac_nhan)}", fontsize=14)
    plt.xlabel("Tọa độ X (Mét)", fontsize=12)
    plt.ylabel("Tọa độ Y (Mét)", fontsize=12)
    plt.colorbar(label='ID Cụm (Đã mã hóa)')
    plt.grid(True, linestyle='--', alpha=0.5)
    
    print("Đang lưu biểu đồ...")
    plt.savefig('Ket_qua_Phan_Cum_CanTho.png')
    print("Hoàn tất!")