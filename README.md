# Iot_sensor_regression_classification
코드 실행 방법
1. https://www.kaggle.com/datasets/razanihababdellatif/food-spoilage-iot-dataset 에서 데이터를 zip 파일로 다운 받는다.

<img width="993" height="398" alt="스크린샷 2026-12-12 165556" src="https://github.com/user-attachments/assets/bf6547ab-d791-4daa-b906-f6832497a2c5" />


2. 다운 받은 archive.zip 파일의 압축을 푼다.
3. 압축을 푼 archive 파일에 IoT_Electronic_Nose_Challenge.csv 파일이 있는지 확인한다. (또는 1 ~ 3번의 과정을 생락하고 GitHub에 업로드 되어있는 IoT_Electronic_Nose_Challenge.csv 데이터 파일 사용 가능)
4. GitHub 사이트에서 기계학습실습_기말 과제.ipynb를 다운 받는다.
5. Google Colab을 열고 '노트 업로드' 아이콘을 누른 뒤, 4번에서 다운 받은 ipynb 파일을 업로드 한다.

<img width="555" height="135" alt="스크린샷 2026-12-12 165800" src="https://github.com/user-attachments/assets/481669e0-12be-4088-9529-8b00b0cefcc6" />

6. 파일를 불러왔다면, 노트북 화면의 왼쪽에 있는 '명령어' 아이콘을 확인한다.
7. '명령어' 아이콘 아래의 6번째에 있는 파일 아이콘을 선택한다.

<img width="293" height="298" alt="스크린샷 2026-12-12 164100" src="https://github.com/user-attachments/assets/22a3a7df-c347-4da9-a78e-ab3c31084ef5" />

8. 이후, 가장 처음에 있는 '세션 저장소에 업로드' 아이콘을 눌러 3번에서 확인한 데이터를 불러온다.

<img width="270" height="292" alt="스크린샷 2026-12-12 163918" src="https://github.com/user-attachments/assets/4dd0094b-7f15-4283-bd26-7e112fc4fe69" />

9. 데이터를 업로드 한 뒤, 런타임 경고가 뜬다면 '확인' 버튼을 누른다.

<img width="369" height="124" alt="스크린샷 2026-12-12 164132" src="https://github.com/user-attachments/assets/f9186f63-7346-4edc-ae7d-1ac3d2e3c4ef" />

10. 데이터를 성공적으로 불러왔다면 주어진 코드를 순서대로 진행한다.

*데이터 설명

본 데이터셋은 IoT 전자코(e-Nose) 센서와 식품의 보관 환경 정보를 바탕으로 식품의 신선도 및 부패 정도를 분석하기 위한 데이터이다. 각 행은 특정 식품 품목에 대한 센서 측정 기록을 나타내며, 센서 측정값과 보관 환경 정보 등을 활용하여 식품의 총균수(Target_TVC_log10)와 부패 등급(Target_Spoilage_Class)을 예측할 수 있다.

하나의 데이터셋으로 총균수를 예측하는 회귀 문제와 부패 등급을 예측하는 다중분류 문제를 모두 수행할 수 있고 이상치와 결측치 모두 존재한다.

- Timestamp: IoT 센서 측정 일시 (문자형, YYYY-MM-DD HH:MM:SS)
- Item_ID: 개별 육류 포장 단위 고유 식별 번호 (숫자형, 정수)
- Facility_ID: 공급망 내 측정 발생 물리적 위치 (문자형, 예: Warehouse, Retail, Transit)
- Meat_Type: 육류 종류 (문자형, 예: Chicken, Beef, Lamb, Pork)
- Packaging: 보존·포장 방식 (문자형, 예: Aerobic, Vacuum, MAP)
- Elapsed_Time_Hours: 초기 포장 후 경과된 누적 시간 (숫자형, 정수, hour)
- Ambient_Temp_C: 주변 온도 (숫자형, 실수, °C)
- Ambient_Humidity_Pct: 주변 상대습도 (숫자형, 실수, %)
- Sensor_MQ2_ADC: MQ2 가스 센서의 16비트 ADC VOC 원시 측정값 (숫자형, 실수)
- Sensor_MQ3_ADC: MQ3 가스 센서의 16비트 ADC VOC 원시 측정값 (숫자형, 실수)
- Sensor_MQ4_ADC: MQ4 가스 센서의 16비트 ADC VOC 원시 측정값 (숫자형, 실수)
- Sensor_MQ8_ADC: MQ8 가스 센서의 16비트 ADC VOC 원시 측정값 (숫자형, 실수)
- Sensor_MQ135_ADC: MQ135 가스 센서의 16비트 ADC VOC 원시 측정값 (숫자형, 실수)
- Sensor_MQ137_ADC: MQ137 가스 센서의 16비트 ADC VOC 원시 측정값 (숫자형, 실수)
- Target_TVC_log10: 총균수(TVC) 상용로그(log10) 값, 회귀 정답 열 (숫자형, 실수)
- Target_Spoilage_Class: 신선도·부패 등급, 다중분류 정답 열 (문자형, Fresh, Acceptable, Spoiled)

  데이터 구성 샘플 수: 150,830개, 피처 수: 16개

*원본 데이터와의 차별점

- 정답 열이 결측치로 되어있는 샘플은 drop한 뒤 진행하였다.
- 원본 데이터에 포함된 Item_ID를 기준으로 품목별 데이터를 그룹화하고, GroupShuffleSplit을 적용하여 학습 데이터와 테스트 데이터에 동일한 품목이 중복되지 않도록 분리하였다.
- 이를 통해 기존에 학습하지 않은 새로운 품목에 대한 모델의 일반화 성능을 평가하고자 하였다.
- 또한, 원본 데이터에 단순히 머신러닝 모델을 적용하는 데 그치지 않고 CatBoost와 LightGBM 단일 모델 및 앙상블 모델을 각각 구현하여 성능을 비교하고, 품목 단위의 데이터 분리 환경에서 각 모델의 성능과 한계를 분석하고자 한다.

*평가 지표 선정 이유

- MAE : 실제 TVC(총균수) 값과 예측값 사이의 평균적인 오차 크기를 직관적으로 확인할 수 있어 회귀 모델의 성능 평가에 적합하다고 판단하였다.
- accuracy : 전체 데이터 중 정확하게 예측한 비율을 확인하여 부패 등급에 대한 전반적인 분류 성능을 평가하기 위해 선정하였다.
- f1-score : 정밀도와 재현율을 함께 고려하여 accuracy만으로 파악하기 어려운 클래스별 예측 성능을 보완하기 위해 선정하였다.
