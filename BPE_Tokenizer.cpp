#include <iostream>
#include <string>
#include <regex>
#include <vector>
#include <map>
#include <cstdint>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

class BPE_Tokenizer {
    public:
        std::regex rgx { R"(\w+\s*|[^\w\s]+\s*|\s+)"};

        std::vector<std::string> words {};
        std::vector<std::vector<std::uint32_t>> words_ids {};
        int counter {0};
        int vocab_size {50000};
        std::vector<std::string> vocab {};
        std::vector<std::vector<std::uint32_t>> vocab_ids {};
        struct Merge {
            std::uint32_t k1 {};
            std::uint32_t k2 {};
            std::uint32_t v {};
        };

        std::vector<std::string> vocab_str {};
        std::vector<Merge> merges {};
        std::map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> unmerges {};

        // std::pair<std::uint32_t,std::string> BOD_TOKEN {};
        // std::pair<std::uint32_t,std::string> SYSTEM_TOKEN {};
        // std::pair<std::uint32_t,std::string> USER_TOKEN {};
        // std::pair<std::uint32_t,std::string> ASSISTANT_TOKEN {};
        // std::pair<std::uint32_t,std::string> END_TOKEN {};
        // std::pair<std::uint32_t,std::string> PAD_TOKEN {};

        std::unordered_map<std::uint32_t, std::string> SPECIALS {};

        std::vector<std::uint32_t> decode(std::vector<std::uint32_t> v,std::vector<Merge> merges,bool skip_special_tokens) {
            for (int i = 0; i < v.size();i++){
                if ((v[i] == BOD_TOKEN.first || v[i] == SYSTEM_TOKEN.first|| v[i] == USER_TOKEN.first|| v[i] == ASSISTANT_TOKEN.first|| v[i] == END_TOKEN.first|| v[i] == PAD_TOKEN.first) && (skip_special_tokens == true)) {
                    continue;
                }

                for(auto it = merges.rbegin(); it != merges.rend(); ++it){
                    if ((*it).v == v[i]){
                        v[i] = (*it).k1;
                        v.insert(v.begin() + i + 1,(*it).k2);
                    }
                }
            }

            return v;

        }






        
        std::map<std::string, std::uint32_t> word_token_freq {};
        void create_word_token_freq(std::vector<std::string> v_texts) {

            for(int text_id = 0; text_id < v_texts.size(); text_id++){
                std::string text {v_texts[text_id]};
                auto words_begin = std::sregex_iterator(text.begin(),text.end(),rgx);
                auto words_end = std::sregex_iterator();
                
                for (std::sregex_iterator i = words_begin; i != words_end; ++i)
                {
                    std::smatch match = *i;
                    std::string match_str = match.str();
                    
                    std::cout << "'" << match_str << "'" << '\n';
                    // words.insert(words.end(),match_str);

                    words.push_back(match_str);

                    if (word_token_freq.find(match_str) != word_token_freq.end()){
                        word_token_freq[match_str] += 1;
                    } else {
                        word_token_freq[match_str] = 1;
                    }
                }

            }
            
        }


        std::uint32_t next_token_id {256};

        void train(std::string) {

            while (vocab.size() < vocab_size - 6) {
                std::map<std::pair<std::uint32_t, std::uint32_t>, int> subword_freqs {};
                int max_subword_freqs {0};
                std::pair<std::uint32_t,std::uint32_t> max_subword_freqs_key {};
                
                for (auto& [key,value] :word_token_freq){
                    std::vector<std::uint32_t> ids;
                    ids.reserve(key.size());
                    for (unsigned char c : key){
                        ids.push_back(c);
                    }

                    for (auto& m: merges){

                        for (int i = 0;i < ids.size(); i++){
                            if (i + 1 < ids.size() ){
                                if (ids[i] == m.k1){
                                    if (ids[i+1] == m.k2){
                                        ids[i] = m.v;
                                        ids.erase(ids.begin() + i + 1);
                                    }
                                }
                                    
                            }
                        }

                    }

                    for (int j = 0; j < ids.size(); j++){
                        if (j + 1 < ids.size()){

                            std::pair<uint32_t,uint32_t> sw {ids[j],ids[j+1]};
                            
                            subword_freqs[sw] += value;
                            if (subword_freqs[sw] > max_subword_freqs) {
                                max_subword_freqs = subword_freqs[sw];
                                max_subword_freqs_key = sw;
                            }
                        }
                    }

                    if (max_subword_freqs == 0){
                        continue;
                    } else if (max_subword_freqs == 1){
                        break;
                    } else {
                        merges.push_back({max_subword_freqs_key.first,max_subword_freqs_key.second,next_token_id});
                        unmerges[next_token_id] = max_subword_freqs_key;
                        
                        std::vector<std::uint32_t> v_decoded = decode(ids,merges,true);

                        vocab_ids.push_back(v_decoded);

                        std::string v_decoded_str(v_decoded.begin(),v_decoded.end());

                        vocab_str.push_back(v_decoded_str);
                        next_token_id += 1;
                    }
                    


                }
                

            }
            SPECIALS {
                    {next_token_id,"<|BOD|>"},
                    {next_token_id+1,"<|SYSTEM|>"},
                    {next_token_id+2,"<|USER|>"},
                    {next_token_id+3,"<|ASSISTANT|>"},
                    {next_token_id+4,"<|END|>"},
                    {next_token_id+5,"<|PAD|>"}
            }
            
        }

        std::vector<std::vector<std::uint32_t>> batch_encode(std::vector<std::string> vec_docs){
            std::vector<std::vector<std::uint32_t>> vec_enc_docs {};
            vec_enc_docs.reserve(vec_docs.size());
            for (const auto& d : vec_docs){
                vec_enc_docs.push_back(encode(d,true));
            }
            return vec_enc_docs;

        }


        std::vector<std::uint32_t> encode(std::string text,bool add_bos){

            std::vector<std::uint32_t> words_tokenized {};
            std::vector<std::uint32_t> word_ids {};
            if (add_bos == true){
                word_ids.push_back(BOD.first);
            }
            for (unsigned char c : text){

                word_ids.push_back(c);
                
                
            }
            words_ids.push_back(word_ids);
            words_tokenized.insert(words_tokenized.end(),word_ids.begin(),word_ids.end());

            for (auto& m: merges){

                for (int i = 0;i < words_tokenized.size(); i++){
                    if (i + 1 < words_tokenized.size() ){
                        if (words_tokenized[i] == m.k1){
                            if (words_tokenized[i+1] == m.k2){
                                words_tokenized[i] = m.v;
                                words_tokenized.erase(words_tokenized.begin() + i + 1);
                            }
                        }
                            
                    }
                }

            }
            return words_tokenized;
        }

        std::string decode_full(std::vector<std::uint32_t> ids,bool skip_special_tokens){
            std::vector<std::uint32_t> decoded_ids{};
            decoded_ids = decode(ids,merges,true);
            std::string text_decoded {};
            for (auto id : decoded_ids){
                auto it = SPECIALS.find(id);
                if(skip_special_tokens == false){
                    
                    if (it != SPECIALS.end()){
                        text_decoded.append(it->second);
                        continue;
                    }

                }
                else{

                    if(it != SPECIALS.end()){
                        
                        continue;
                    }
                    
                }
                text_decoded.push_back(static_cast<char>(id));
            }
            std::cout << text_decoded;
            return text_decoded;
        }

        std::vector<std::string> batch_decode(std::vector<std::vector<std::uint32_t>> batch_ids){
            std::vector<std::string> batch_decoded_docs;
            for (const auto& ids : batch_ids){
                batch_decoded_docs.push_back(decode_full(ids));
            }
            return batch_decoded_docs;
        }
        
};


PYBIND11_MODULE(bpe_tokenizer, m) {
    py::class_<BPE_Tokenizer>(m, "BPE_Tokenizer")
        .def(py::init<>())
        .def("create_word_token_freq", &BPE_Tokenizer::create_word_token_freq)
        .def("train", &BPE_Tokenizer::train)
        .def("encode", &BPE_Tokenizer::encode)
        .def("decode_full", &BPE_Tokenizer::decode_full)
        .def("batch_encode", &BPE_Tokenizer::batch_encode)
        .def("batch_decode", &BPE_Tokenizer::batch_decode);
}


