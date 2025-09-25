import cv2
import face_recognition
import numpy as np

# Загружаем изображения людей для распознавания и кодируем их
known_face_encodings = []
known_face_names = []

# Загрузка и кодирование изображения человека 1
image_of_person1 = face_recognition.load_image_file("person1.jpg")
person1_encoding = face_recognition.face_encodings(image_of_person1)[0]
known_face_encodings.append(person1_encoding)
known_face_names.append("Vladimir")

# Добавьте столько людей, сколько вам нужно

# Инициализация видеопотока с веб-камеры
video_capture = cv2.VideoCapture(0)

# Переменные для оптимизации
process_this_frame = True

while True:
    # Захват кадра
    ret, frame = video_capture.read()
    if not ret:
        print("Не удалось получить кадр с камеры.")
        break

    # Уменьшение размера кадра для ускорения обработки (можно настроить соотношение)
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    # Конвертация BGR (который использует OpenCV) в RGB (который использует face_recognition)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Обрабатываем каждый второй кадр для экономии ресурсов
    if process_this_frame:
        # Нахождение всех лиц и их кодировок в текущем кадре
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        face_names = []
        for face_encoding in face_encodings:
            # Проверяем, совпадает ли лицо с известными
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Неизвестный"

            # Используем расстояние до ближайшего лица для лучшего результата
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = known_face_names[best_match_index]

            face_names.append(name)

    process_this_frame = not process_this_frame

    # Отображение результатов
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        # Масштабируем координаты обратно, так как мы уменьшали кадр в 4 раза
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # Рисуем рамку вокруг лица
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

        # Рисуем подпись с именем
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

    # Вывод итогового изображения
    cv2.imshow('Video', frame)

    # Выход по нажатию 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Освобождаем ресурсы
video_capture.release()
cv2.destroyAllWindows()