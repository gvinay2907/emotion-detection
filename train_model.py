import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# Dataset paths
train_dir = 'fer2013/train'
test_dir = 'fer2013/test'

# Image generators
train_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_dir, target_size=(48,48), color_mode='grayscale',
    batch_size=64, class_mode='categorical'
)

test_gen = test_datagen.flow_from_directory(
    test_dir, target_size=(48,48), color_mode='grayscale',
    batch_size=64, class_mode='categorical'
)

# CNN model
model = Sequential([
    Conv2D(32,(3,3), activation='relu', input_shape=(48,48,1)),
    MaxPooling2D(2,2),
    Conv2D(64,(3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(train_gen.num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train
model.fit(train_gen, validation_data=test_gen, epochs=15)

# Save
model.save('emotion_model.h5')
print("✅ Model saved as emotion_model.h5")
