"""Keras Q-networks used in the Mario DQN comparison."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


@keras.utils.register_keras_serializable(package="mario_rl")
class LearnedPositionEmbedding(layers.Layer):
    """Add a trainable position vector to each frame token."""

    def build(self, input_shape):
        self.position_vectors = self.add_weight(
            name="position_vectors",
            shape=(int(input_shape[1]), int(input_shape[2])),
            initializer="glorot_uniform",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        return inputs + self.position_vectors[tf.newaxis, :, :]


@keras.utils.register_keras_serializable(package="mario_rl")
class LastFrameToken(layers.Layer):
    """Select the most recent contextualized frame token."""

    def call(self, inputs):
        return inputs[:, -1, :]


@keras.utils.register_keras_serializable(package="mario_rl")
class CausalTransformerBlock(layers.Layer):
    """A pre-norm causal self-attention block for the frame sequence."""

    def __init__(self, d_model=128, num_heads=4, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        if d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.dropout_rate = dropout
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=dropout,
        )
        self.attention_dropout = layers.Dropout(dropout)
        self.norm1 = layers.LayerNormalization(epsilon=1e-5)
        self.feed_forward = keras.Sequential(
            [
                layers.Dense(2 * d_model, activation="gelu"),
                layers.Dropout(dropout),
                layers.Dense(d_model),
            ],
            name="feed_forward",
        )
        self.ffn_dropout = layers.Dropout(dropout)
        self.norm2 = layers.LayerNormalization(epsilon=1e-5)

    def build(self, input_shape):
        self.attention.build(input_shape, input_shape, input_shape)
        self.attention_dropout.build(input_shape)
        self.norm1.build(input_shape)
        self.feed_forward.build(input_shape)
        self.ffn_dropout.build(input_shape)
        self.norm2.build(input_shape)
        super().build(input_shape)

    def call(self, inputs, training=None):
        attended = self.attention(
            query=inputs,
            value=inputs,
            key=inputs,
            use_causal_mask=True,
            training=training,
        )
        x = self.norm1(inputs + self.attention_dropout(attended, training=training))
        transformed = self.feed_forward(x, training=training)
        return self.norm2(x + self.ffn_dropout(transformed, training=training))

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "d_model": self.d_model,
                "num_heads": self.num_heads,
                "dropout": self.dropout_rate,
            }
        )
        return config


def build_q_network(
    architecture: str,
    observation_shape: tuple[int, int, int] = (4, 84, 84),
    num_actions: int = 7,
    learning_rate: float = 2.5e-4,
    compile_model: bool = True,
) -> keras.Model:
    """Build a CNN baseline or a CNN plus temporal-transformer Q-network.

    Observations use Gymnasium's (frames, height, width) layout. The transformer
    applies a shared CNN to each frame, then attends over the frame sequence.
    """
    if len(observation_shape) != 3:
        raise ValueError("Expected observation shape (frames, height, width)")
    frame_count, height, width = observation_shape
    observation = keras.Input(shape=observation_shape, dtype=tf.float32, name="frames")

    if architecture == "cnn":
        x = layers.Permute((2, 3, 1), name="channels_last")(observation)
        x = layers.Rescaling(1.0 / 255.0, name="normalize_pixels")(x)
        x = layers.Conv2D(32, 8, strides=4, activation="relu", name="conv_1")(x)
        x = layers.Conv2D(64, 4, strides=2, activation="relu", name="conv_2")(x)
        x = layers.Conv2D(64, 3, strides=1, activation="relu", name="conv_3")(x)
        x = layers.Flatten()(x)
        x = layers.Dense(128, activation="relu", name="value_features")(x)
        q_values = layers.Dense(num_actions, name="q_values")(x)
        model_name = "cnn_dqn"
    elif architecture == "transformer":
        x = layers.Reshape((frame_count, height, width, 1), name="add_frame_channels")(observation)
        x = layers.TimeDistributed(layers.Rescaling(1.0 / 255.0), name="normalize_frames")(x)
        x = layers.TimeDistributed(
            layers.Conv2D(16, 8, strides=4, activation="relu"), name="frame_conv_1"
        )(x)
        x = layers.TimeDistributed(
            layers.Conv2D(32, 4, strides=2, activation="relu"), name="frame_conv_2"
        )(x)
        x = layers.TimeDistributed(
            layers.Conv2D(32, 3, strides=1, activation="relu"), name="frame_conv_3"
        )(x)
        x = layers.TimeDistributed(layers.Flatten(), name="frame_flatten")(x)
        x = layers.TimeDistributed(layers.Dense(128, activation="relu"), name="frame_embedding")(x)
        x = LearnedPositionEmbedding(name="frame_positions")(x)
        for block_index in range(2):
            x = CausalTransformerBlock(
                d_model=128,
                num_heads=4,
                dropout=0.1,
                name=f"temporal_transformer_{block_index + 1}",
            )(x)
        x = LastFrameToken(name="current_state_token")(x)
        x = layers.Dense(128, activation="relu", name="value_features")(x)
        q_values = layers.Dense(num_actions, name="q_values")(x)
        model_name = "cnn_transformer_dqn"
    else:
        raise ValueError("architecture must be 'cnn' or 'transformer'")

    model = keras.Model(observation, q_values, name=model_name)
    if compile_model:
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss=keras.losses.Huber(),
        )
    return model
