import cv2
import numpy as np
import os
import sys
import tensorflow as tf

from sklearn.model_selection import train_test_split

EPOCHS = 10
IMG_WIDTH = 30
IMG_HEIGHT = 30
NUM_CATEGORIES = 43
TEST_SIZE = 0.4


def main():

    # Check command-line arguments
    if len(sys.argv) not in [2, 3]:
        sys.exit("Usage: python traffic.py data_directory [model.h5]")

    # Get image arrays and labels for all image files
    images, labels = load_data(sys.argv[1])

    # Split data into training and testing sets
    labels = tf.keras.utils.to_categorical(labels)
    x_train, x_test, y_train, y_test = train_test_split(
        np.array(images), np.array(labels), test_size=TEST_SIZE
    )

    # Get a compiled neural network
    model = get_model()

    # Fit model on training data
    model.fit(x_train, y_train, epochs=EPOCHS)

    # Evaluate neural network performance
    model.evaluate(x_test, y_test, verbose=2)

    # Save model to file
    if len(sys.argv) == 3:
        filename = sys.argv[2]
        model.save(filename)
        print(f"Model saved to {filename}.")


def load_data(data_dir):
    """
    Load image data from directory data_dir.

    Assume data_dir has one directory named after each category, numbered
    0 through NUM_CATEGORIES - 1. Inside each category directory will be some
    number of image files.

    Return tuple (images, labels). images should be a list of all
    of the images in the data directory, where each image is formatted as a
    numpy ndarray with dimensions IMG_WIDTH x IMG_HEIGHT x 3. labels should
    be a list of integer labels, representing the categories for each of the
    corresponding images.
    """
    images = []
    labels = []
    
    # Проходим по всем категориям (директориям 0..NUM_CATEGORIES-1)
    for category in range(NUM_CATEGORIES):
        category_dir = os.path.join(data_dir, str(category))
        
        # Проверяем, существует ли директория категории
        if not os.path.isdir(category_dir):
            continue
            
        # Проходим по всем файлам в директории категории
        for filename in os.listdir(category_dir):
            # Строим полный путь к файлу
            filepath = os.path.join(category_dir, filename)
            
            # Проверяем, что это файл (а не директория)
            if os.path.isfile(filepath):
                try:
                    # Читаем изображение с помощью OpenCV
                    img = cv2.imread(filepath)
                    
                    # Проверяем, что изображение успешно загружено
                    if img is not None:
                        # Изменяем размер изображения до заданных размеров
                        resized_img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
                        
                        # Нормализуем значения пикселей к диапазону [0, 1]
                        normalized_img = resized_img / 255.0
                        
                        # Добавляем изображение и метку в списки
                        images.append(normalized_img)
                        labels.append(category)
                except Exception as e:
                    print(f"Error processing file {filepath}: {e}")
                    continue
    
    return (images, labels)


def get_model():
    """
    Returns a compiled convolutional neural network model. Assume that the
    input_shape of the first layer is (IMG_WIDTH, IMG_HEIGHT, 3).
    The output layer should have NUM_CATEGORIES units, one for each category.
    """
    # Создаем последовательную модель
    model = tf.keras.models.Sequential()
    
    # Первый сверточный слой с 32 фильтрами размером 3x3
    model.add(tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu", input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)
    ))
    
    # Первый слой MaxPooling для уменьшения размерности
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(2, 2)))
    
    # Второй сверточный слой с 64 фильтрами
    model.add(tf.keras.layers.Conv2D(64, (3, 3), activation="relu"))
    
    # Второй слой MaxPooling
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(2, 2)))
    
    # Третий сверточный слой с 128 фильтрами
    model.add(tf.keras.layers.Conv2D(128, (3, 3), activation="relu"))
    
    # Третий слой MaxPooling
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(2, 2)))
    
    # Слой для преобразования 2D-данных в 1D
    model.add(tf.keras.layers.Flatten())
    
    # Слой Dropout для предотвращения переобучения (отключаем 50% нейронов)
    model.add(tf.keras.layers.Dropout(0.5))
    
    # Полносвязный скрытый слой с 256 нейронами
    model.add(tf.keras.layers.Dense(256, activation="relu"))
    
    # Второй слой Dropout
    model.add(tf.keras.layers.Dropout(0.3))
    
    # Еще один полносвязный слой с 128 нейронами
    model.add(tf.keras.layers.Dense(128, activation="relu"))
    
    # Выходной слой с NUM_CATEGORIES нейронами (по одному на каждую категорию)
    # Используем softmax для получения вероятностей каждой категории
    model.add(tf.keras.layers.Dense(NUM_CATEGORIES, activation="softmax"))
    
    # Компилируем модель
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    return model


if __name__ == "__main__":
    main()