import sys
import tensorflow as tf
import numpy as np

from PIL import Image, ImageDraw, ImageFont
from transformers import AutoTokenizer, TFBertForMaskedLM

# Pre-trained masked language model
MODEL = "bert-base-uncased"

# Number of predictions to generate
K = 3

# Constants for generating attention diagrams
FONT = ImageFont.truetype("assets/fonts/OpenSans-Regular.ttf", 28)
GRID_SIZE = 40
PIXELS_PER_WORD = 200


def main():
    text = input("Text: ")

    # Tokenize input
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    inputs = tokenizer(text, return_tensors="tf")
    mask_token_index = get_mask_token_index(tokenizer.mask_token_id, inputs)
    if mask_token_index is None:
        sys.exit(f"Input must include mask token {tokenizer.mask_token}.")

    # Use model to process input
    model = TFBertForMaskedLM.from_pretrained(MODEL)
    result = model(**inputs, output_attentions=True)

    # Generate predictions
    mask_token_logits = result.logits[0, mask_token_index]
    top_tokens = tf.math.top_k(mask_token_logits, K).indices.numpy()
    for token in top_tokens:
        print(text.replace(tokenizer.mask_token, tokenizer.decode([token])))

    # Visualize attentions
    visualize_attentions(inputs.tokens(), result.attentions)


def get_mask_token_index(mask_token_id, inputs):
    """
    Return the index of the token with the specified mask_token_id, or
    None if not present in the inputs.
    """
    # Get the input IDs as a list
    input_ids = inputs["input_ids"].numpy()[0]
    
    # Find the index of the mask token
    for i, token_id in enumerate(input_ids):
        if token_id == mask_token_id:
            return i
    
    return None


def get_color_for_attention_score(attention_score):
    """
    Return a tuple of three integers representing a shade of gray for the
    given attention_score. Each value should be in the range [0, 255].
    """
    # Convert attention score to RGB value (0-255)
    # Linear scaling: score=0 -> 0, score=1 -> 255
    gray_value = int(attention_score * 255)
    
    # Ensure value is in range [0, 255]
    gray_value = max(0, min(255, gray_value))
    
    # Return as RGB tuple (all values equal for gray)
    return (gray_value, gray_value, gray_value)


def visualize_attentions(tokens, attentions):
    """
    Produce a graphical representation of self-attention scores.

    For each attention layer, one diagram should be generated for each
    attention head in the layer. Each diagram should include the list of
    tokens in the sentence. The filename for each diagram should
    include both the layer number (starting count from 1) and head number
    (starting count from 1).
    """
    # attentions is a tuple of tensors
    # shape: (num_layers, batch_size, num_heads, seq_len, seq_len)
    
    num_layers = len(attentions)
    
    for layer_idx in range(num_layers):
        # Get attention weights for this layer
        layer_attentions = attentions[layer_idx]
        
        # Batch size is 1, so we take index 0
        layer_attentions_batch = layer_attentions[0]
        
        num_heads = layer_attentions_batch.shape[0]
        
        for head_idx in range(num_heads):
            # Get attention weights for this specific head
            attention_weights = layer_attentions_batch[head_idx]
            
            # Generate diagram (layer and head are 1-indexed in filename)
            generate_diagram(
                layer_number=layer_idx + 1,
                head_number=head_idx + 1,
                tokens=tokens,
                attention_weights=attention_weights
            )


def generate_diagram(layer_number, head_number, tokens, attention_weights):
    """
    Generate a diagram representing the self-attention scores for a single
    attention head. The diagram shows one row and column for each of the
    tokens, and cells are shaded based on attention_weights, with lighter
    cells corresponding to higher attention scores.

    The diagram is saved with a filename that includes both the layer_number
    and head_number.
    """
    # Convert tensor to numpy array if needed
    if hasattr(attention_weights, 'numpy'):
        attention_weights = attention_weights.numpy()
    
    # Create new image
    num_tokens = len(tokens)
    image_size = GRID_SIZE * num_tokens + PIXELS_PER_WORD
    img = Image.new("RGBA", (image_size, image_size), "black")
    draw = ImageDraw.Draw(img)

    # Draw each token onto the image
    for i, token in enumerate(tokens):
        # Draw token columns (rotated text on the left)
        token_image = Image.new("RGBA", (image_size, image_size), (0, 0, 0, 0))
        token_draw = ImageDraw.Draw(token_image)
        token_draw.text(
            (image_size - PIXELS_PER_WORD, PIXELS_PER_WORD + i * GRID_SIZE),
            token,
            fill="white",
            font=FONT
        )
        token_image = token_image.rotate(90)
        img.paste(token_image, mask=token_image)

        # Draw token rows (normal text on the top)
        _, _, width, _ = draw.textbbox((0, 0), token, font=FONT)
        draw.text(
            (PIXELS_PER_WORD - width, PIXELS_PER_WORD + i * GRID_SIZE),
            token,
            fill="white",
            font=FONT
        )

    # Draw attention grid
    for i in range(num_tokens):
        y = PIXELS_PER_WORD + i * GRID_SIZE
        for j in range(num_tokens):
            x = PIXELS_PER_WORD + j * GRID_SIZE
            color = get_color_for_attention_score(attention_weights[i][j])
            draw.rectangle((x, y, x + GRID_SIZE, y + GRID_SIZE), fill=color)

    # Save image
    img.save(f"Attention_Layer{layer_number}_Head{head_number}.png")


if __name__ == "__main__":
    main()