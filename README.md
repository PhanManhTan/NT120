# Phân loại luồng mạng InSDN bằng Decision Tree

Dự án dùng hai cây quyết định CART tự triển khai trong `decision_tree.py`. Tầng 1 phân biệt luồng `Normal` và `Attack`. Tầng 2 nhận các luồng do tầng 1 gắn cờ khi dự đoán và phân loại thành `BFA`, `BOTNET`, `DDoS`, `DoS`, `Probe`, `U2R` hoặc `Web-Attack`.

## Cài đặt và chạy

Mở thư mục này trong VS Code, cài hai extension **Python** và **Jupyter** của Microsoft, rồi chạy các lệnh sau trong terminal ở thư mục gốc của dự án.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Mở `04_custom_decision_tree.ipynb`, chọn kernel `.venv` và bấm **Run All**. Notebook này tự gọi bước làm sạch và tiền xử lý trước khi huấn luyện cả hai tầng. Thư mục làm việc của kernel có thể là thư mục gốc hoặc `notebooks/`.

## Cấu trúc dự án

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── decision_tree.py
├── dataset/
│   └── InSDN_DatasetCSV/
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_data_preprocessing.ipynb
│   ├── 04_custom_decision_tree.ipynb
│   └── workspace_check.ipynb
├── models/
└── reports/
    └── custom_decision_tree_results.txt
```

| Notebook | Nội dung |
|---|---|
| [`01_exploratory_data_analysis.ipynb`](notebooks/01_exploratory_data_analysis.ipynb) | Khảo sát 84 cột, phân bố nhãn, dòng trùng và giá trị bất thường trên dữ liệu gốc. |
| [`02_data_cleaning.ipynb`](notebooks/02_data_cleaning.ipynb) | Chuẩn hóa nhãn, loại một dòng trùng hoàn toàn, đánh dấu giá trị bất khả thi thành `NaN`, tách định danh và hai cột cổng khỏi đầu vào. |
| [`03_data_preprocessing.ipynb`](notebooks/03_data_preprocessing.ipynb) | Chia theo nhóm đầu vào giống nhau. Fit median, one-hot `Protocol` và loại cột hằng riêng trên train của mỗi tầng. |
| [`04_custom_decision_tree.ipynb`](notebooks/04_custom_decision_tree.ipynb) | Chạy hai cây tự viết, báo cáo metric, vẽ ROC, hiển thị cây, xuất luật và lấy đường cắt tỉa. |
| [`workspace_check.ipynb`](notebooks/workspace_check.ipynb) | Notebook phụ từng dùng để kiểm tra thư mục làm việc. |

Ba CSV nằm trong [`dataset/InSDN_DatasetCSV/`](dataset/InSDN_DatasetCSV/). Báo cáo đánh giá nằm trong [`reports/`](reports/).

## Dữ liệu và cấu hình đã chọn

Sau khi loại dòng trùng hoàn toàn, còn **343.888 luồng**. Mỗi nhóm gồm các luồng có cùng 77 giá trị đầu vào sau làm sạch và chỉ xuất hiện ở một tập. Sau tiền xử lý, mỗi tầng có **67 đặc trưng**.

| Tập | Số luồng | Số luồng U2R |
|---|---:|---:|
| Train | 207.957 | 10 |
| Validation | 67.966 | 4 |
| Test | 67.965 | 3 |

| Tầng | Dữ liệu huấn luyện | `max_depth` | `min_samples_leaf` | `class_weight` |
|---|---|---:|---:|---|
| 1 | Toàn bộ train | 12 | 5 | `None` |
| 2 | Các luồng có nhãn tấn công thật trong train | 18 | 2 | `None` |

## Cây quyết định tự triển khai

[`decision_tree.py`](decision_tree.py) tự tính Gini, tìm ngưỡng chia, dựng cây, tính xác suất tại lá và cắt tỉa theo cost-complexity. `tune(X, y, param_grid, groups=...)` dùng cross-validation để chọn siêu tham số và lưu `best_params_`. Khi dùng dữ liệu InSDN để tune, hãy giữ nhóm và fit tiền xử lý trong từng fold. `save(path)` và `DecisionTree.load(path)` lưu và đọc cây từ tệp `.joblib`. Khi nhận luồng thô, cần giữ cả bộ tiền xử lý đã fit.

## Kết quả đánh giá

| Chỉ số | Validation | Test |
|---|---:|---:|
| F1 phát hiện Attack | 99,97% | 99,97% |
| Macro F1 trên tám lớp của toàn hệ thống | 94,91% | 85,88% |

Trên tập test đã dùng trước đây, tầng 2 phân loại đúng **0/3 luồng U2R**. Báo cáo lưu chỉ số theo từng lớp. [Kết quả chi tiết](reports/custom_decision_tree_results.txt)

## Nạp lại mô hình đã lưu

Thư mục [`models/`](models/) chứa hai cây tự triển khai và hai bộ tiền xử lý. Dùng cặp tệp cùng tầng. Ví dụ, để dự đoán tầng 1 trên bảng `X` gồm 77 cột sau làm sạch stateless:

```python
import joblib
from decision_tree import DecisionTree

preprocessor = joblib.load("models/stage1_preprocessor.joblib")
tree = DecisionTree.load("models/stage1_decision_tree.joblib")
y_pred = tree.predict(preprocessor.transform(X))
```

Nhãn `1` là Attack. Với những dòng dự đoán là Attack, lấy chính các dòng đó từ `X` rồi áp dụng `stage2_preprocessor.joblib` và `stage2_decision_tree.joblib` để nhận nhãn tấn công.

Tệp đã lưu được tạo bằng Python 3.12.3, joblib 1.6.0, NumPy 2.5.5, pandas 3.1.1 và scikit-learn 1.9.1. Dùng các phiên bản này khi cần nạp lại mô hình và chỉ nạp tệp joblib từ nguồn tin cậy.
