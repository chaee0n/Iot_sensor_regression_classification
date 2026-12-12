# Iot_sensor_regression_classification
코드 실행 방법
1. https://www.kaggle.com/datasets/razanihababdellatif/food-spoilage-iot-dataset 에서 데이터를 다운 받는다.
2. 다운 받은 archive.zip 파일의 압축을 푼다.
3. 압축을 푼 archive 파일에 IoT_Electronic_Nose_Challenge.csv 파일이 있는지 확인한다. (또는 위의 과정을 생락하고 GitHub에 업로드 되어있는 IoT_Electronic_Nose_Challenge.csv 데이터 파일 사용 가능)
4. GitHub 사이트에서 기계학습실습_기말 과제.ipynb를 다운 받는다.
5. Google Colab을 열고 코드를 실행할 빈 노트북을 하나 생성한다.
6. 생성한 노트북을 연 뒤, 왼쪽 상단의 파일 -> 노트 업로드를 통해 4번에서 다운 받은 ipynb 파일을 업로드 한다.
7. 코드를 불러왔다면, 노트의 '명령어' 아래의 왼쪽 아이콘 중, 파일 아이콘을 선택한다.
8. 이후, 가장 처음에 있는 '세션 저장소에 업로드' 아이콘을 눌러 3번에서 확인한 데이터를 불러온다.
9. 데이터를 성공적으로 불러왔다면 주어진 코드를 순서대로 진행한다.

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
