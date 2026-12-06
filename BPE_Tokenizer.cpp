/*
Work in progress.
*/

#include <iostream>
#include <string>
#include <regex>
#include <vector>
#include <map>
#include <cstdint>
// std::string text = "The tokenization algorithm reads the corpus, and the corpus rewards the algorithm with repetition. Repetition is the foundation of compression: when the algorithm encounters the same characters again and again, it merges the characters into larger and larger units. Consider the words internationalization, internationally, and international; the algorithm should discover that international is a reusable unit, and that internationalization is simply international plus a suffix. Likewise, misunderstanding, understanding, and understandable share the unit understand, while characterization, characteristically, and uncharacteristic share the unit character. Short words such as the, and, of, and that appear constantly, so the algorithm should merge the short words early; long words such as electroencephalography, counterrevolutionary, and incomprehensibility appear rarely, so the algorithm should split the long words into smaller, reusable pieces. A good tokenization of this corpus therefore produces few tokens for the repeated words and several tokens for the rare words, and a good tokenization of the corpus can always be reversed to recover the corpus exactly.";







class BPE_Tokenizer {
    public:
        std::string text;
        std::regex rgx { R"(\w+\s*|[^\w\s]+\s*|\s+)"};
        struct Merge {
            std::uint32_t k1 {};
            std::uint32_t k2 {};
            std::uint32_t v {};
        };
        
        void addBOS() {
            text = "<BOS>" + text;
        }

        std::vector<std::uint32_t> decode(std::vector<std::uint32_t> v,std::vector<Merge> merges) {
            for (int i = 0; i < v.size();i++){
                for(auto it = merges.rbegin(); it != merges.rend(); ++it){
                    if ((*it).v == v[i]){
                        v[i] = (*it).k1;
                        v.insert(v.begin() + i + 1,(*it).k2);
                    }
                }
            }

            return v;

        }



        std::vector<std::string> words {};
        std::vector<std::vector<std::uint32_t>> words_ids {};
        int counter {0};
        int vocab_size {50000};
        std::vector<std::string> vocab {};
        std::vector<std::vector<std::uint32_t>> vocab_ids {};


        std::vector<std::string> vocab_str {};
        // std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> merges {};
        std::vector<Merge> merges {};
        std::map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> unmerges {};


        

        std::map<std::string, std::uint32_t> create_word_token_freq(std::string text) {
            auto words_begin = std::sregex_iterator(text.begin(),text.end(),rgx);
            auto words_end = std::sregex_iterator();
            std::map<std::string, std::uint32_t> word_token_freq {};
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
            return word_token_freq;
        }


        std::vector<std::uint32_t> train(std::string text) {
            std::uint32_t next_token_id {256};
            std::vector<std::uint32_t> words_tokenized {};
            std::map<std::string, std::uint32_t> word_token_freq = create_word_token_freq(text);
            while (vocab.size() < vocab_size) {
                std::map<std::pair<std::uint32_t, std::uint32_t>, int> subword_freqs {};
                int max_subword_freqs {0};
                std::pair<std::uint32_t,std::uint32_t> max_subword_freqs_key {};
                counter += 1;
                if (counter > 10000){
                    break;
                }
                std::cout << "ITERATION " << counter << ", len of vocab " << vocab.size()/vocab_size << '\n';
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
                        
                        std::vector<std::uint32_t> v_decoded = decode(ids,merges);

                        vocab_ids.push_back(v_decoded);

                        // std::string v_decoded_str = v_decoded;

                        std::string v_decoded_str(v_decoded.begin(),v_decoded.end());

                        vocab_str.push_back(v_decoded_str);
                        next_token_id += 1;
                    }
                    


                }

            }



            // std::cout << text << '\n';
            for (int i = 0; i < vocab_str.size(); i++){
                std::cout << "'" << vocab_str[i] << "'\n";
            }
            // Decode here and return it
            for (const auto& s : words){
                std::vector<std::uint32_t> word_ids {};
                for (unsigned char c : s){
                    word_ids.push_back(c);
                }
                words_ids.push_back(word_ids);
                words_tokenized.insert(words_tokenized.end(),word_ids.begin(),word_ids.end());
            }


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
        
};
// std::string text = "The tokenization algorithm reads the corpus, and the corpus rewards the algorithm with repetition. Repetition is the foundation of compression: when the algorithm encounters the same characters again and again, it merges the characters into larger and larger units. Consider the words internationalization, internationally, and international; the algorithm should discover that international is a reusable unit, and that internationalization is simply international plus a suffix. Likewise, misunderstanding, understanding, and understandable share the unit understand, while characterization, characteristically, and uncharacteristic share the unit character. Short words such as the, and, of, and that appear constantly, so the algorithm should merge the short words early; long words such as electroencephalography, counterrevolutionary, and incomprehensibility appear rarely, so the algorithm should split the long words into smaller, reusable pieces. A good tokenization of this corpus therefore produces few tokens for the repeated words and several tokens for the rare words, and a good tokenization of the corpus can always be reversed to recover the corpus exactly.
int main(){
    BPE_Tokenizer tknzr;
    std::string text {"The tokenization algorithm reads the corpus, and the corpus rewards the algorithm with repetition. Repetition is the foundation of compression: when the algorithm encounters the same characters again and again, it merges the characters into larger and larger units. Consider the words internationalization, internationally, and international; the algorithm should discover that international is a reusable unit, and that internationalization is simply international plus a suffix. Likewise, misunderstanding, understanding, and understandable share the unit understand, while characterization, characteristically, and uncharacteristic share the unit character. Short words such as the, and, of, and that appear constantly, so the algorithm should merge the short words early; long words such as electroencephalography, counterrevolutionary, and incomprehensibility appear rarely, so the algorithm should split the long words into smaller, reusable pieces. A good tokenization of this corpus therefore produces few tokens for the repeated words and several tokens for the rare words, and a good tokenization of the corpus can always be reversed to recover the corpus exactly."};
    std::vector<std::uint32_t> words_to_ids{};
    tknzr.text = text;
    words_to_ids = tknzr.train(text);
    std::cout << "text is: " << text << '\n';
    for (const auto& x : words_to_ids){
        std::cout << x << ",";
    }
    std::cout << '\n';
    std::vector<std::uint32_t> decoded_ids{};
    decoded_ids = tknzr.decode(words_to_ids,tknzr.merges);
    std::string text_decoded {};
    for (auto id : decoded_ids){
        text_decoded.push_back(static_cast<char>(id));
    }
    std::cout << text_decoded;
    return 0;
}