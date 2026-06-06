from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def tokenize_text(texts,
                  max_words=10000,
                  max_len=100):

    tokenizer = Tokenizer(num_words=max_words)

    tokenizer.fit_on_texts(texts)

    sequences = tokenizer.texts_to_sequences(texts)

    X = pad_sequences(
        sequences,
        maxlen=max_len
    )

    return X, tokenizer