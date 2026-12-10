from database import add_model


# add_model(
#     model_name="EfficientNetB0 Last70 Dropout0.10",
#     model_type="cnn",
#     model_path=(
#         "saved_models/"
#         "efficientnetb0_last70_warmup3_dropout010_epochs_25.keras"
#     ),
#     accuracy=0.9211,
#     loss=0.1993,
#     precision_score=0.92,
#     recall_score=0.92,
#     f1_score=0.92,
#     epochs=25,
#     dropout_rate=0.10,
#     preprocessing="resize + grayscale_to_rgb",
#     is_active=True
# )

# add_model(
#     model_name="EfficientNetB0 Last50",
#     model_type="cnn",
#     model_path=(
#         "saved_models/"
#         "efficientnetb0_last50_epochs_25.keras"
#     ),
#     accuracy=0.9079,
#     loss=0.2384,
#     precision_score=0.91,
#     recall_score=0.91,
#     f1_score=0.91,
#     epochs=25,
#     dropout_rate=0.15,
#     preprocessing="resize + grayscale_to_rgb",
#     is_active=False
# )

# add_model(
#     model_name="CNN Crop 0.90 Dropout0.15",
#     model_type="cnn",
#     model_path=(
#         "saved_models/"
#         "cnn_crop_090_with_dropout_epochs_25.keras"
#     ),
#     accuracy=0.8684,
#     loss=0.3848,
#     precision_score=0.87,
#     recall_score=0.87,
#     f1_score=0.87,
#     epochs=25,
#     dropout_rate=0.15,
#     preprocessing="center_crop_0.90 + resize + grayscale",
#     is_active=False
# )



add_model(
    model_name="EfficientNetB0 External Retrained 20260530_212736",
    model_type="cnn",
    model_path=r"saved_models\external_retrained_model_20260530_212736.keras",
    accuracy=0.9576,
    loss=0.1198,
    precision_score=0.9576,
    recall_score=0.9576,
    f1_score=0.9576,
    epochs=18,
    dropout_rate=0.10,
    preprocessing="resize + grayscale_to_rgb",
    is_active=True
)




print("Best models added successfully.")