import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
def load_data():
    return pd.read_excel("data/CLB ENGLISH.xlsx")
def preprocess(df):
    df = df.copy()

    for col in [
        'Mục tiêu học',
        'Từng tham gia clb tiếng Anh C3',
        'Thời gian luyện tiếng Anh mỗi tuần',
        'Ảnh hưởng của bạn bè',
        'Độ tự tin nói tiếng Anh'
    ]:
        df[col] = df[col].astype(str).str.strip().str.lower()

    df['Từng tham gia clb tiếng Anh C3'] = df['Từng tham gia clb tiếng Anh C3'].map({'không':0,'có':1})
    df['Mục tiêu học'] = df['Mục tiêu học'].map({'thấp':1,'trung bình':2,'cao':3})
    df['Thời gian luyện tiếng Anh mỗi tuần'] = df['Thời gian luyện tiếng Anh mỗi tuần'].map({'ít':1,'trung bình':2,'nhiều':3})
    df['Ảnh hưởng của bạn bè'] = df['Ảnh hưởng của bạn bè'].map({'không':0,'có':1})
    df['Độ tự tin nói tiếng Anh'] = df['Độ tự tin nói tiếng Anh'].map({'yếu':0,'tốt':1})

    df = df.dropna(subset=['Từng tham gia clb tiếng Anh C3'])

    return df
def plot_participation(df):
    counts = df['Từng tham gia clb tiếng Anh C3'].value_counts()

    plt.figure()
    counts.plot(kind='bar')

    plt.xticks([0,1], ['Không tham gia', 'Có tham gia'], rotation=0)
    plt.title("Số lượng sinh viên tham gia / không tham gia CLB")
    plt.xlabel("Phân loại")
    plt.ylabel("Số sinh viên")

    for i, v in enumerate(counts):
        plt.text(i, v + 1, str(v), ha='center')

    plt.show()


#  MODEL TRAIN
def train_model(df):
    X = df[['Mục tiêu học','Điểm Tiếng Anh','Thời gian luyện tiếng Anh mỗi tuần','Ảnh hưởng của bạn bè','Độ tự tin nói tiếng Anh']]
    y = df['Từng tham gia clb tiếng Anh C3']

    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3,random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(class_weight='balanced')
    model.fit(X_train_scaled, y_train)

    return model, scaler, X_test_scaled, y_test, X.columns


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)

    print("\nAccuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title("Confusion Matrix")
    plt.show()

def show_feature_importance(model, columns):
    coef_df = pd.DataFrame({
        'Feature': columns,
        'Coefficient': model.coef_[0]
    })

    coef_df['Importance'] = coef_df['Coefficient'].abs()
    coef_df = coef_df.sort_values('Importance', ascending=False)

    print("\n=== MỨC ĐỘ ẢNH HƯỞNG ===")
    print(coef_df)

    plt.barh(coef_df['Feature'], coef_df['Importance'])
    plt.gca().invert_yaxis()
    plt.title("Feature Importance")
    plt.show()

def create_full_prediction_file(df, model, scaler):
    X = df[['Mục tiêu học','Điểm Tiếng Anh','Thời gian luyện tiếng Anh mỗi tuần','Ảnh hưởng của bạn bè','Độ tự tin nói tiếng Anh']]
    X_scaled = scaler.transform(X)

    preds = model.predict(X_scaled)
    probs = model.predict_proba(X_scaled)

    df['Dự đoán tham gia CLB'] = ["Có" if p==1 else "Không" for p in preds]
    df['Xác suất tham gia CLB'] = probs[:,1]
    df['Xác suất (%)'] = (probs[:,1] * 100).round(2)

    df.to_excel("predicted_students.xlsx", index=False)

    print("Đã tạo file predicted_students.xlsx đầy đủ!")

def predict_new_student(model, scaler):
    print("\n=== Nhập dữ liệu sinh viên mới ===")

    ten = input("Tên sinh viên: ")
    muc_tieu = int(input("Mục tiêu học (1-3): "))
    diem = float(input("Điểm tiếng Anh: "))
    thoi_gian = int(input("Thời gian học (1-3): "))
    ban_be = int(input("Ảnh hưởng bạn bè (0-1): "))
    tu_tin = int(input("Tự tin (0-1): "))

    new_data = pd.DataFrame([[
        ten, muc_tieu, diem, thoi_gian, ban_be, tu_tin
    ]], columns=[
        'Tên sinh viên',
        'Mục tiêu học',
        'Điểm Tiếng Anh',
        'Thời gian luyện tiếng Anh mỗi tuần',
        'Ảnh hưởng của bạn bè',
        'Độ tự tin nói tiếng Anh'
    ])

    model_input = new_data.drop(columns=['Tên sinh viên'])
    new_scaled = scaler.transform(model_input)

    pred = model.predict(new_scaled)
    prob = model.predict_proba(new_scaled)

    prob_value = prob[0][1]
    label = "Có " if pred[0] == 1 else "Không "

    new_data['Dự đoán tham gia CLB'] = label
    new_data['Xác suất tham gia CLB'] = prob_value
    new_data['Xác suất (%)'] = round(prob_value*100,2)

    print(f" {label} ({round(prob_value*100,2)}%)")

    old_df = pd.read_excel("output/predicted_students.xlsx")
    updated_df = pd.concat([old_df, new_data], ignore_index=True)

    updated_df.to_excel("output/predicted_students.xlsx", index=False)

    print("Đã thêm sinh viên mới vào file!")


def main():
    df = load_data()
    df = preprocess(df)

    plot_participation(df)

    model, scaler, X_test, y_test, columns = train_model(df)

    evaluate(model, X_test, y_test)
    show_feature_importance(model, columns)
    create_full_prediction_file(df, model, scaler)

    while True:
        choice = input("\nBạn có muốn nhập thêm sinh viên? (y/n): ").lower()
        if choice == 'y':
            predict_new_student(model, scaler)
        else:
            break


if __name__ == "__main__":
    main()