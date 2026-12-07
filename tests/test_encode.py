import datetime
import unittest
from types import SimpleNamespace

from loopres.data import TEMPLATE_DATE, encode


class FakeChatTokenizer:
    """One token per character under a Llama-3-shaped chat template: a system header that carries today's date
    unless `date_string` is given, then one tagged turn per message."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        date = kwargs.get("date_string", datetime.date.today().strftime("%d %b %Y"))
        system = "".join(message["content"] for message in messages if message["role"] == "system")
        text = f"<sys>Today Date: {date}\n{system}</sys>"
        text += "".join(f"<{m['role']}>{m['content']}</end>" for m in messages if m["role"] != "system")
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[ord(character) for character in text])

    @staticmethod
    def decode(ids):
        return "".join(map(chr, ids))


class EncodeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = FakeChatTokenizer()

    def test_a_system_message_opens_the_prompt_and_only_the_answer_follows_it(self) -> None:
        tokens, prompt_length = encode(self.tokenizer, "a bottle", "HTS: 9617.00.10", system="You classify goods.")
        prompt, answer = self.tokenizer.decode(tokens[:prompt_length]), self.tokenizer.decode(tokens[prompt_length:])
        self.assertIn("You classify goods.", prompt)
        self.assertTrue(prompt.endswith("<user>a bottle</end><assistant>"))
        self.assertEqual(answer, "HTS: 9617.00.10</end>")

    def test_the_template_date_is_pinned(self) -> None:
        tokens, prompt_length = encode(self.tokenizer, "a bottle", "HTS: 9617.00.10")
        prompt = self.tokenizer.decode(tokens[:prompt_length])
        self.assertIn(f"Today Date: {TEMPLATE_DATE['date_string']}", prompt)

    def test_without_a_system_message_the_conversation_is_the_users_turn_and_the_answer(self) -> None:
        tokens, prompt_length = encode(self.tokenizer, "a bottle", "HTS: 9617.00.10")
        prompt = self.tokenizer.decode(tokens[:prompt_length])
        self.assertTrue(prompt.endswith("\n</sys><user>a bottle</end><assistant>"))


if __name__ == "__main__":
    unittest.main()
