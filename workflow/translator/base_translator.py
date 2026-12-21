"""Machine translation helpers from Spanish to English."""

from typing import List

from deep_translator import GoogleTranslator, MyMemoryTranslator
from pandas.core.frame import DataFrame
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-es-en")
model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-es-en")


class Helsinki:
    """Artificial intelligence model for translating from Spanish to English."""

    def __init__(self):
        """Initialize the translation helpers (tokenizer and model are loaded at module level)."""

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
        self.df_table = table
        data = (self.df_table).copy()
        for i in data.columns:
            values_ = []
            if data[i].dtype == "object":
                res = data[i].unique()
                keys_ = [val for val in res if val is not None]
                try:
                    num_char = int(keys_[0])
                    break
                except:
                    values_ = [self._translate_text_ai(j) for j in keys_]
                    dict_ = dict(zip(keys_, values_))

                    def translate_columns(x):
                        """Translate a unique value using the precomputed dictionary."""
                        try:
                            return dict_[x]
                        except:
                            return x

                    data[i] = data[i].apply(translate_columns)
        return data

    def _translate_text_ai(self, text: str) -> str:
        """Translate a single text using the local opus-mt-es-en transformer model.

        Parameters
        ----------
        - text: str, Spanish text to translate

        Returns
        -------
        - str: English translation of text
        """
        batch = tokenizer([text], return_tensors="pt")
        generated_ids = model.generate(**batch)
        return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
