"""Machine translation helpers from Spanish to English."""

from typing import List

from deep_translator import GoogleTranslator, MyMemoryTranslator
from pandas.core.frame import DataFrame
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

_MODEL_NAME = "Helsinki-NLP/opus-mt-es-en"
_tokenizer = None
_model = None


def _get_model():
    """Load the opus-mt-es-en tokenizer and model lazily (once, on first use)."""
    global _tokenizer, _model
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME)
    if _model is None:
        _model = AutoModelForSeq2SeqLM.from_pretrained(_MODEL_NAME)
    return _tokenizer, _model


class Helsinki:
    """Translation helpers for Spanish-to-English text and tables."""

    def __init__(self):
        """The tokenizer and model are loaded lazily on first use."""

    def translate_text(self, text: str, target: str = "en") -> str:
        """
        Translate a single text using the Google Translator API.

        Parameters
        ----------
        - text: str, text to translate
        - target: str, target language code

        Returns
        -------
        - str: translated text
        """
        translator = GoogleTranslator(source="auto", target=target)
        translation = translator.translate(text)
        return translation

    def translate_batch(self, texts: List[str]) -> List[str]:
        """
        Translate a batch of texts from Spanish to English.

        Parameters
        ----------
        - texts: list of str, texts to translate

        Returns
        -------
        - list of str: translated texts
        """
        translated = MyMemoryTranslator("es", "en").translate_batch(texts)
        return translated

    def translate_table(self, table: DataFrame) -> DataFrame:
        """
        Translate the object-valued columns of a table to English.

        Parameters
        ----------
        - table: pandas.DataFrame, table to translate

        Returns
        -------
        - pandas.DataFrame: table with the object columns translated to English
        """
        data = table.copy()
        for column in data.columns:
            if data[column].dtype == "object":
                keys_ = data[column].dropna().unique()
                if len(keys_) == 0:
                    continue
                try:
                    # Skip columns whose unique values look numeric.
                    int(keys_[0])
                    continue
                except (ValueError, IndexError):
                    pass
                tokenizer, model = _get_model()
                values_ = [self._translate_text_ai(tokenizer, model, j) for j in keys_]
                translation_map = dict(zip(keys_, values_))

                data[column] = data[column].map(translation_map).fillna(data[column])
        return data

    def _translate_text_ai(self, tokenizer, model, text: str) -> str:
        """Translate a single text using the local opus-mt-es-en transformer model.

        Parameters
        ----------
        - tokenizer: AutoTokenizer, tokenizer for the model
        - model: AutoModelForSeq2SeqLM, translation model
        - text: str, Spanish text to translate

        Returns
        -------
        - str: English translation of text
        """
        batch = tokenizer([text], return_tensors="pt")
        generated_ids = model.generate(**batch)
        return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
