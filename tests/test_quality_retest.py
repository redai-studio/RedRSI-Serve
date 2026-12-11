import unittest
import types
from collections import UserDict
from redrsi_serve.quality_retest import numeric_answer, score_response, encode_question


class QualityScoringTests(unittest.TestCase):
    def test_native_batch_encoding_keeps_the_single_input_without_truncating_rows(self):
        tokenizer=types.SimpleNamespace(apply_chat_template=lambda *a,**k:UserDict(input_ids=[[1,2,3]],attention_mask=[[1,1,1]]))
        self.assertEqual(encode_question(tokenizer,'question'),[1,2,3])
        tokenizer.apply_chat_template=lambda *a,**k:{'input_ids':[[1,2],[3,4]]}
        with self.assertRaises(ValueError):encode_question(tokenizer,'question')

    def test_numeric_equivalence_and_final_answer(self):
        self.assertEqual(numeric_answer('earlier #### 3\nfinal #### 1,200.00'),numeric_answer('#### 1200'))
        self.assertIsNone(numeric_answer('The answer is 1200'))
        self.assertIsNone(numeric_answer('#### NaN'))

    def test_truncated_answer_cannot_pass(self):
        response={'text':'#### 4','meta_info':{'finish_reason':{'type':'length'},'completion_tokens':100}}
        self.assertFalse(score_response(response,numeric_answer('#### 4'))['correct'])
        response['meta_info']['finish_reason']={'type':'stop'}
        self.assertTrue(score_response(response,numeric_answer('#### 4'))['correct'])


if __name__=='__main__':unittest.main()
