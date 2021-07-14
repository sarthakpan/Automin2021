import csv
import os
import pickle
import re
import sys
from collections import namedtuple
from typing import Dict, List, Tuple, Union

import numpy as np
import pandas as pd
import pycrfsuite
import torch
from flair.data import Sentence
from flair.models import SequenceTagger
from numpy import ndarray
from rouge_score import rouge_scorer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from spacy.lang.en import English
from summa.summarizer import summarize
from tqdm import tqdm
from transformers import (BartForConditionalGeneration, BartTokenizer,
                          BertModel, BertTokenizer, PreTrainedModel,
                          PreTrainedTokenizer)

inputFolder = sys.argv[1]
outputFolder = os.path.dirname(sys.argv[1])+'_minute/'

if not os.path.exists(outputFolder):
    os.makedirs(outputFolder)

min_word_in_line = 1
specialCharacter = "!@#$%^*()_+~}{|:><?;-+"
my_dir = ""

with open('cont.pickle', 'rb') as handle:
    contractions = pickle.load(handle)

tagger_pos = SequenceTagger.load('pos-fast')

DialogUtterance = namedtuple("DialogUtterance",
                             ("act_tag", "speaker", "pos", "text", "fileName"))
PosTag = namedtuple("PosTag", ("token", "pos"))

tagger = pycrfsuite.Tagger()
tagger.open('baseline_model_new.crfsuite')

minute = '''Attendees: {attendees}

Summary:
{summary}'''

scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL', 'rougeLsum'],
                                  use_stemmer=True)


def eliminate_irrelevant_tokens(data, filename):
    data = str(data).strip()
    while data.find('<') != -1:
        st_pos = int(data.find('<'))
        end_pos = None
        try:
            for pos_i in range(st_pos, len(data) + 1):
                if data[pos_i] in ['>', ')']:
                    end_pos = int(pos_i)
                    break

            token = data[st_pos:end_pos + 1]
            data = data.replace(token, '')
        except Exception as e:
            print(f'Exception "{e}", occured for "{data}"')
            print('Filename: ', filename)
            token = data[st_pos:st_pos + 1]
            data = data.replace(token, '')

    data = ' '.join(data.split())
    return data


def pos_tagged(sent):
    sentence = Sentence(sent.split())
    tagger_pos.predict(sentence)
    tags = [(token.text, token.labels[0].value) for token in sentence.tokens]
    ans = ""
    for ele in tags:
        ans += ele[0]
        ans += '/'
        ans += ele[1]
        ans += ' '
    return " ".join(ans.split())


def cln_word(word):
    if '/' in word:
        return []
    if '\'' in word:
        if word.lower() in contractions:
            return contractions[word.lower()].split()
    punc = [',', '.', '?', ';', '!']
    if (word[-1] in punc):
        return [word[:-1], word[-1]]
    else:
        return [word]


def create_csv(fname, text):
    data = []
    for idx, row in text.iterrows():
        new_sent = []
        for ele in row['pos'].split():
            new_sent.extend(cln_word(ele))
        data.append((row['speaker'], " ".join(new_sent)))

    with open(fname + '.csv', 'w', newline='', encoding='utf-8') as file:
        fieldnames = ['speaker', 'pos']
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for ele in data:
            writer.writerow({'speaker': ele[0], 'pos': pos_tagged(ele[1])})


def make_grammer_file(transcript_path):
    data = ''
    lines = []
    temp_data = []
    speakers = []
    with open(transcript_path, 'r', encoding='utf-8') as f_ob:
        data = f_ob.readlines()
        for line_i in data:
            if line_i != '\n':
                p = '^(\[|\()\s*(?!ORGANIZATION|PROJECT)[A-Z]+\d{0,3}\s*(\]|\))'
                if re.search(p, line_i) != None:
                    res = re.search(p, line_i)
                    speaker_i = res.group()
                try:
                    line_i = line_i.replace('(', "[").replace(')', ']')
                    speaker_i = speaker_i.replace('(', '[').replace(')', ']')
                    line_i = line_i.replace(speaker_i, '')

                    line_i = re.sub('^(:|\s)', "", line_i, flags=re.I)
                    line_i = re.sub('´|’|‘', "'", line_i, flags=re.I)
                    line_i = re.sub("[A-Za-z0-9']+-(\.?,?)[^\w<(\[]",
                                    '',
                                    line_i,
                                    flags=re.I)
                    line_i = re.sub('–|„|…|¨|\^|-|&|\.{2,}',
                                    '',
                                    line_i,
                                    flags=re.I)
                    line_i = re.sub('”', '"', line_i, flags=re.I)
                    line_i = re.sub('\\b\W?so\W{0,2}\\b',
                                    '',
                                    line_i,
                                    flags=re.I)
                    line_i = re.sub('(yeah+|ya+|yep+|yup+|yes+),?\.?',
                                    "yes",
                                    line_i,
                                    flags=re.I)
                    line_i = re.sub('(no+|naw|nope),?\.?',
                                    "no",
                                    line_i,
                                    flags=re.I)
                    line_i = re.sub(
                        "\\b(aha+|ah+|uh-huh|um-hum|uhm+|uh+|um+|mh+m+|huh+|oh|buh+|o{3}|em(,|.|m+,|)$|e+h+m+|e{2,}h+|hm+|mm+)\\b,?\.?\??!?",
                        '',
                        line_i,
                        flags=re.I)
                    line_i = re.sub('(okaye|okay|ok+),?\.?',
                                    "ok",
                                    line_i,
                                    flags=re.I)
                    line_i = line_i.replace('-', '')
                    line_i = eliminate_irrelevant_tokens(
                        str(line_i), transcript_path)
                    line_i = re.sub(r'\b(\w+)(,?\s)(\1\b)+',
                                    r'\1',
                                    line_i,
                                    flags=re.IGNORECASE)

                    if len(line_i.split(' ')) > min_word_in_line:
                        speakers.append(speaker_i)
                        if line_i[-1] not in ['.', '?', ',', '!']:
                            line_i += '.'
                        lines.append(line_i.strip())
                except Exception as e:
                    print(f'Exception Reason: "{e}"')
                    print('Exception File: ', transcript_path)
                    print('Exception Data ', line_i)

    speaker_list = np.unique(speakers)
    df = pd.DataFrame(list(zip(speakers, lines)), columns=['speaker', 'pos'])
    return df, speaker_list


def get_utterances_from_file(dialog_csv_file, dialog_csv_filename):
    reader = csv.DictReader(dialog_csv_file)
    path = dialog_csv_filename.split("\\")
    return [_dict_to_dialog_utterance(du_dict, path[-1]) for du_dict in reader]


def get_utterances_from_filename(dialog_csv_filename):
    with open(dialog_csv_filename, "r") as dialog_csv_file:
        return get_utterances_from_file(dialog_csv_file, dialog_csv_filename)


def _dict_to_dialog_utterance(du_dict, dialog_csv_filename):
    for k, v in du_dict.items():
        if len(v.strip()) == 0:
            du_dict[k] = None
    du_dict["act_tag"] = None
    du_dict["text"] = None
    if du_dict["pos"]:
        du_dict["pos"] = [
            PosTag(*token_pos_pair.split("/"))
            for token_pos_pair in du_dict["pos"].split()
        ]
    du_dict["fileName"] = dialog_csv_filename

    return DialogUtterance(**du_dict)


def createFeatureList(files):
    xTrain = []
    fileNames = []
    for utterances in files:
        file = []
        first = True
        speaker = ''
        previous_label = ''
        for dialogUtterance in utterances:
            fileName = dialogUtterance.fileName
            feature = []
            if first:
                feature.append('1')
                feature.append('0')
                speaker = dialogUtterance.speaker
                first = False
            else:
                feature.append('0')
                if dialogUtterance.speaker == speaker:
                    feature.append('0')
                else:
                    feature.append('1')
                    speaker = dialogUtterance.speaker
            specialCharcterFlag = '0'
            if dialogUtterance.pos:
                for posTag in dialogUtterance.pos:
                    feature.append("TOKEN_" + posTag.token)
                    feature.append(posTag.token)
                    if posTag.token in specialCharacter:
                        specialCharcterFlag = '1'
                for posTag in dialogUtterance.pos:
                    feature.append("POS_" + posTag.pos)
            file.append(feature)
        xTrain.append(file)
        fileNames.append(fileName)
    return xTrain, fileNames


def frame_ans(question_utter, ques_string, dialogUtterance, ans_string, wh):
    article = question_utter.speaker + " asked "
    article += ques_string
    if wh:
        article += (" and " + dialogUtterance.speaker + " replied ")
        article += ans_string
        return article
    if dialogUtterance.act_tag == "ny" or dialogUtterance.act_tag == "na":
        article += (" " + dialogUtterance.speaker + " agreed .")
    else:
        article += (" " + dialogUtterance.speaker + " disagreed .")
    return article


def match(ques, ans):
    ques_words = []
    if ques.speaker == ans.speaker:
        return 0
    if ques.pos:
        for posTag in ques.pos:
            ques_words.append(posTag.token)
    else:
        return 0
    count_match = 0
    if ans.pos:
        for posTag in ans.pos:
            if posTag.token in ques_words:
                count_match += 1
    else:
        return 0
    return count_match / (1.0 * len(ques_words))


def clean_text(filepath):
    files_test = [get_utterances_from_filename(filepath)]
    xTest, filenames_test = createFeatureList(files_test)

    yPred = [tagger.tag(xseq) for xseq in xTest]

    ignore_tags = [
        "b", "%", "fo_o_fw_by_bc", "x", "fc", "bk", "h", "qy^d", "bh", "b^m",
        "qo", "^h", "ng", "br", "fp", "qrr", "arp_nd", "t3", "t1", "bd",
        "aap_am", "^g", "qw^d", "fa", "ft"
    ]
    answer_tags = ["ny", "nn", "na"]
    question_tags = ["qy"]
    question_wh = ["qw", "qh"]

    replaced_by = {}
    replaced_by["aa"] = " agreed ."
    replaced_by["ba"] = " appreciated ."

    i_list = ["i", "me"]
    i_list_poss = ["my"]
    you_list = ["you"]
    you_list_poss = ["your"]

    thresh_match = 0.3
    files_test = get_utterances_from_filename(filepath)
    article_list = []
    files_list = []
    article = []
    lastSpeaker = "X"
    currentSpeaker = "X"
    question_save = None
    wh_question = 0
    wh_question_save = None
    iterr_i = 0
    for iterr_j, dialogUtterance in enumerate(files_test):
        pos_string = ""
        if dialogUtterance.pos:
            for posTag in dialogUtterance.pos:
                if posTag.pos == "UH":
                    continue
                new_token = posTag.token
                if posTag.token.lower() in i_list:
                    new_token = dialogUtterance.speaker
                if posTag.token.lower() in i_list_poss:
                    new_token = dialogUtterance.speaker + "\'s "
                if posTag.token.lower() in you_list:
                    new_token = lastSpeaker
                if posTag.token.lower() in you_list_poss:
                    new_token = lastSpeaker + "\'s "
                if posTag.token.lower() == "am":
                    new_token = "is"
                pos_string += (" " + new_token)
        if not dialogUtterance.speaker == currentSpeaker:
            lastSpeaker = currentSpeaker
            currentSpeaker = dialogUtterance.speaker
        if yPred[iterr_i][iterr_j] in ignore_tags:
            continue
        if yPred[iterr_i][iterr_j] in question_tags:
            question_save_string = pos_string
            question_save = dialogUtterance
            continue
        if yPred[iterr_i][iterr_j] in question_wh:
            wh_question_save = dialogUtterance
            wh_question_save_string = pos_string
            wh_question = 1
            continue
        sent_formed = ""
        if wh_question > 0:
            match_score = match(wh_question_save, dialogUtterance)
            wh_question += 1
            if match_score > thresh_match and wh_question < 10:
                ans_string = frame_ans(wh_question_save,
                                       wh_question_save_string,
                                       dialogUtterance, pos_string, 1)
                sent_formed += (ans_string)
                wh_question = 0
                wh_question_save = None
        if sent_formed == "" and yPred[iterr_i][iterr_j] in replaced_by:
            sent_formed += dialogUtterance.speaker
            sent_formed += replaced_by[yPred[iterr_i][iterr_j]]
        if sent_formed == "" and yPred[iterr_i][iterr_j] in answer_tags:
            if question_save == None:
                continue
            if not question_save.speaker == dialogUtterance.speaker:
                ans_string = frame_ans(question_save, question_save_string,
                                       dialogUtterance, pos_string, 0)
                sent_formed += ans_string
                question_save = None
        if sent_formed == "":
            sent_formed = pos_string
        article.append(sent_formed.strip())
    article = "\n".join(article)
    return article


class SentenceHandler(object):
    def __init__(self, language=English):
        self.nlp = language()

        try:
            self.nlp.add_pipe(self.nlp.create_pipe('sentencizer'))
            self.is_spacy_3 = False
        except Exception:
            self.nlp.add_pipe("sentencizer")
            self.is_spacy_3 = True

    def sentence_processor(self,
                           doc,
                           min_length: int = 40,
                           max_length: int = 600) -> List[str]:
        to_return = []

        for c in doc.sents:
            if max_length > len(c.text.strip()) > min_length:

                if self.is_spacy_3:
                    to_return.append(c.text.strip())
                else:
                    to_return.append(c.string.strip())

        return to_return

    def process(self,
                body: str,
                min_length: int = 40,
                max_length: int = 600) -> List[str]:
        doc = self.nlp(body)
        return self.sentence_processor(doc, min_length, max_length)

    def __call__(self,
                 body: str,
                 min_length: int = 40,
                 max_length: int = 600) -> List[str]:
        return self.process(body, min_length, max_length)


class ClusterFeatures(object):
    def __init__(self,
                 features: ndarray,
                 algorithm: str = 'kmeans',
                 pca_k: int = None,
                 random_state: int = 12345):
        if pca_k:
            self.features = PCA(n_components=pca_k).fit_transform(features)
        else:
            self.features = features

        self.algorithm = algorithm
        self.pca_k = pca_k
        self.random_state = random_state

    def __get_model(self, k: int):
        if self.algorithm == 'gmm':
            return GaussianMixture(n_components=k,
                                   random_state=self.random_state)
        return KMeans(n_clusters=k, random_state=self.random_state)

    def __get_centroids(self, model):
        if self.algorithm == 'gmm':
            return model.means_
        return model.cluster_centers_

    def __find_closest_args(self, centroids: np.ndarray) -> Dict:
        centroid_min = 1e10
        cur_arg = -1
        args = {}
        used_idx = []

        for j, centroid in enumerate(centroids):

            for i, feature in enumerate(self.features):
                value = np.linalg.norm(feature - centroid)

                if value < centroid_min and i not in used_idx:
                    cur_arg = i
                    centroid_min = value

            used_idx.append(cur_arg)
            args[j] = cur_arg
            centroid_min = 1e10
            cur_arg = -1

        return args

    def cluster(self,
                ratio: float = 0.1,
                num_sentences: int = None) -> List[int]:
        if num_sentences is not None:
            if num_sentences == 0:
                return []

            k = min(num_sentences, len(self.features))
        else:
            k = max(int(len(self.features) * ratio), 1)

        model = self.__get_model(k).fit(self.features)

        centroids = self.__get_centroids(model)
        cluster_args = self.__find_closest_args(centroids)

        sorted_values = sorted(cluster_args.values())
        return sorted_values


class BertParent(object):
    MODELS = {
        'bert-base-uncased': (BertModel, BertTokenizer),
        'facebook/bart-large-cnn':
        (BartForConditionalGeneration, BartTokenizer),
        'bert-large-uncased': (BertModel, BertTokenizer)
    }

    def __init__(self,
                 model: str,
                 custom_model: PreTrainedModel = None,
                 custom_tokenizer: PreTrainedTokenizer = None):
        base_model, base_tokenizer = self.MODELS.get(model, (None, None))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        if custom_model:
            self.model = custom_model.to(self.device)
        else:
            self.model = base_model.from_pretrained(
                model, output_hidden_states=True).to(self.device)
        if custom_tokenizer:
            self.tokenizer = custom_tokenizer
        else:
            self.tokenizer = base_tokenizer.from_pretrained(model)
        self.model.eval()

    def tokenize_input(self, text: str) -> torch.tensor:
        tokenized_text = self.tokenizer.tokenize(text)
        indexed_tokens = self.tokenizer.convert_tokens_to_ids(tokenized_text)
        return torch.tensor([indexed_tokens]).to(self.device)

    def _pooled_handler(self, hidden: torch.Tensor,
                        reduce_option: str) -> torch.Tensor:
        if reduce_option == 'max':
            return hidden.max(dim=1)[0].squeeze()

        elif reduce_option == 'median':
            return hidden.median(dim=1)[0].squeeze()

        return hidden.mean(dim=1).squeeze()

    def extract_embeddings(self,
                           text: str,
                           hidden: Union[List[int], int] = -2,
                           reduce_option: str = 'mean',
                           hidden_concat: bool = False) -> torch.Tensor:
        tokens_tensor = self.tokenize_input(text)
        pooled, hidden_states = self.model(tokens_tensor)[-2:]

        if reduce_option == 'concat_last_4':
            last_4 = [hidden_states[i] for i in (-1, -2, -3, -4)]
            cat_hidden_states = torch.cat(tuple(last_4), dim=-1)
            return torch.mean(cat_hidden_states, dim=1).squeeze()

        elif reduce_option == 'reduce_last_4':
            last_4 = [hidden_states[i] for i in (-1, -2, -3, -4)]
            return torch.cat(tuple(last_4), dim=1).mean(axis=1).squeeze()

        elif type(hidden) == int:
            hidden_s = hidden_states[hidden]
            return self._pooled_handler(hidden_s, reduce_option)

        elif hidden_concat:
            last_states = [hidden_states[i] for i in hidden]
            cat_hidden_states = torch.cat(tuple(last_states), dim=-1)
            return torch.mean(cat_hidden_states, dim=1).squeeze()

        last_states = [hidden_states[i] for i in hidden]
        hidden_s = torch.cat(tuple(last_states), dim=1)

        return self._pooled_handler(hidden_s, reduce_option)

    def create_matrix(self,
                      content: List[str],
                      hidden: Union[List[int], int] = -2,
                      reduce_option: str = 'mean',
                      hidden_concat: bool = False) -> ndarray:
        return np.asarray([
            np.squeeze(
                self.extract_embeddings(
                    t,
                    hidden=hidden,
                    reduce_option=reduce_option,
                    hidden_concat=hidden_concat).data.cpu().numpy())
            for t in content
        ])

    def __call__(self,
                 content: List[str],
                 hidden: int = -2,
                 reduce_option: str = 'mean',
                 hidden_concat: bool = False) -> ndarray:
        return self.create_matrix(content, hidden, reduce_option,
                                  hidden_concat)


class ModelProcessor(object):
    aggregate_map = {
        'mean': np.mean,
        'min': np.min,
        'median': np.median,
        'max': np.max,
    }

    def __init__(self,
                 model: str = 'bert-large-uncased',
                 custom_model: PreTrainedModel = None,
                 custom_tokenizer: PreTrainedTokenizer = None,
                 hidden: Union[List[int], int] = -2,
                 reduce_option: str = 'mean',
                 sentence_handler: SentenceHandler = SentenceHandler(),
                 random_state: int = 12345,
                 hidden_concat: bool = False):
        np.random.seed(random_state)
        self.model = BertParent(model, custom_model, custom_tokenizer)
        self.hidden = hidden
        self.reduce_option = reduce_option
        self.sentence_handler = sentence_handler
        self.random_state = random_state
        self.hidden_concat = hidden_concat

    def cluster_runner(
            self,
            content: List[str],
            ratio: float = 0.2,
            algorithm: str = 'kmeans',
            use_first: bool = True,
            num_sentences: int = None) -> Tuple[List[str], np.ndarray]:

        if num_sentences is not None:
            num_sentences = num_sentences if use_first else num_sentences

        hidden = self.model(content,
                            self.hidden,
                            self.reduce_option,
                            hidden_concat=self.hidden_concat)
        hidden_args = ClusterFeatures(hidden,
                                      algorithm,
                                      random_state=self.random_state).cluster(
                                          ratio, num_sentences)

        if use_first:

            if not hidden_args:
                hidden_args.append(0)

            elif hidden_args[0] != 0:
                hidden_args.insert(0, 0)

        sentences = [content[j] for j in hidden_args]
        embeddings = np.asarray([hidden[j] for j in hidden_args])

        return sentences, embeddings

    def __run_clusters(self,
                       content: List[str],
                       ratio: float = 0.2,
                       algorithm: str = 'kmeans',
                       use_first: bool = True,
                       num_sentences: int = None) -> List[str]:

        sentences, _ = self.cluster_runner(content, ratio, algorithm,
                                           use_first, num_sentences)
        return sentences

    def run(self,
            body: str,
            ratio: float = 0.2,
            min_length: int = 40,
            max_length: int = 600,
            use_first: bool = True,
            algorithm: str = 'kmeans',
            num_sentences: int = None,
            return_as_list: bool = False) -> Union[List, str]:

        sentences = self.sentence_handler(body, min_length, max_length)

        if sentences:
            sentences = self.__run_clusters(sentences, ratio, algorithm,
                                            use_first, num_sentences)

        if return_as_list:
            return sentences
        else:
            return ' '.join(sentences)

    def __call__(
        self,
        body: str,
        ratio: float = 0.2,
        min_length: int = 40,
        max_length: int = 600,
        use_first: bool = True,
        algorithm: str = 'kmeans',
        num_sentences: int = None,
        return_as_list: bool = False,
    ) -> str:

        return self.run(body,
                        ratio,
                        min_length,
                        max_length,
                        algorithm=algorithm,
                        use_first=use_first,
                        num_sentences=num_sentences,
                        return_as_list=return_as_list)


class Summarizer(ModelProcessor):
    def __init__(self,
                 model: str = 'bert-large-uncased',
                 custom_model: PreTrainedModel = None,
                 custom_tokenizer: PreTrainedTokenizer = None,
                 hidden: Union[List[int], int] = -2,
                 reduce_option: str = 'mean',
                 sentence_handler: SentenceHandler = SentenceHandler(),
                 random_state: int = 12345,
                 hidden_concat: bool = False):

        super(Summarizer,
              self).__init__(model, custom_model, custom_tokenizer, hidden,
                             reduce_option, sentence_handler, random_state,
                             hidden_concat)


bart_model = Summarizer('facebook/bart-large-cnn')


def write_MoM(filename, attendees='', summary=''):
    summary = minute.format(attendees=attendees, summary=summary)
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(summary)


def get_original_minute_filenames(path):
    folders = os.listdir(path)
    transcript_path = []
    for folder in folders:
        folder_file_path = path + '/' + str(folder)
        files = os.listdir(folder_file_path)
        for file_i in files:
            if 'minute' in file_i:
                transcript_path.append(folder_file_path + '/' + file_i)
                break
    return transcript_path


def write_scores_to_csv(output_filename, scores, filenames):

    rouge_types = sorted(scores[0].keys())

    with open(output_filename, "w") as out_file:
        out_file.write("FileName")
        for rouge_type in rouge_types:
            out_file.write(",{t}-P,{t}-R,{t}-F".format(t=rouge_type))
        out_file.write("\n")
        for i, result in enumerate(scores):
            out_file.write("%s" % filenames[i].split('/')[-2])
            for rouge_type in rouge_types:
                out_file.write(
                    ",%f,%f,%f" %
                    (result[rouge_type].precision, result[rouge_type].recall,
                     result[rouge_type].fmeasure))
            out_file.write("\n")


def get_scores(org_min_files, pred_dir):
    scores = []
    for of in sorted(org_min_files):
        pf = pred_dir + of.split('/')[-2] + '.txt'
        scores.append(scorer.score(open(of).read(), open(pf).read()))
    return scores


org_min_files = get_original_minute_filenames(inputFolder)

for folder in tqdm(os.listdir(inputFolder)):
    folder_file_path = inputFolder + '/' + str(folder)
    files = os.listdir(folder_file_path)
    for file_i in files:
        if 'transcript' in file_i:
            transcript_path = folder_file_path + '/' + file_i
            df, speaker_list = make_grammer_file(transcript_path)
            create_csv('temp', df)
            ext_text = clean_text('temp.csv')
            textrank_summary = summarize(ext_text, ratio=0.5, split=True)
            textrank_summary = '\n'.join(textrank_summary)
            bart_summary = bart_model(textrank_summary,
                                      num_sentences=45,
                                      return_as_list=False)
            bart_summary = bart_summary.replace('\n', '')
            bart_summary = re.sub('(\. ?)(\[ ?[A-Z0-9]+\])', '\\1\n\n\\2',
                                  bart_summary)
            write_MoM(outputFolder + transcript_path.split('/')[-2] + '.txt',
                      ', '.join(speaker_list), bart_summary)
            continue

# score_list = get_scores(org_min_files,'test_minutes/')
# write_scores_to_csv('test_score.csv',score_list,org_min_files)
