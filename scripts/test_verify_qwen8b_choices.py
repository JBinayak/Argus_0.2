import unittest
from verify_qwen8b_choices_result import score_rows


class IndependentChoiceScoring(unittest.TestCase):
    def test_argmax_and_stable_loss_with_extreme_logits(self):
        rows=[{'id':'a','action':'rub_dorsum'}]
        records=[{'id':'a','class_logits':[-1000,-1000,1000,-1000,-1000,-1000,-1000,-1000,-1000],
                  'raw_response':'rub_dorsum'}]
        score,loss,pred=score_rows(rows,records)
        self.assertEqual(score['correct'],1);self.assertEqual(loss,0)

    def test_wrong_argmax_duplicate_id_and_nonfinite_rejected(self):
        rows=[{'id':'a','action':'rub_dorsum'}]
        record={'id':'a','class_logits':[0,0,9,0,0,0,0,0,0],'raw_response':'rub_palms'}
        with self.assertRaises(ValueError):score_rows(rows,[record])
        record['raw_response']='rub_dorsum'
        with self.assertRaises(ValueError):score_rows(rows,[record,record])
        record['id']='foreign'
        with self.assertRaises(ValueError):score_rows(rows,[record])
        record['id']='a'
        record['class_logits'][0]=float('nan')
        with self.assertRaises(ValueError):score_rows(rows,[record])


if __name__=='__main__':unittest.main()
