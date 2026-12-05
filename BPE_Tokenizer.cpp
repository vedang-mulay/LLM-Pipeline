/*
Work in progress.
*/

#include <iostream>
#include <string>
#include <regex>
#include <vector>
#include <map>
#include <cstdint>
std::string text = "The tokenization algorithm reads the corpus, and the corpus rewards the algorithm with repetition. Repetition is the foundation of compression: when the algorithm encounters the same characters again and again, it merges the characters into larger and larger units. Consider the words internationalization, internationally, and international; the algorithm should discover that international is a reusable unit, and that internationalization is simply international plus a suffix. Likewise, misunderstanding, understanding, and understandable share the unit understand, while characterization, characteristically, and uncharacteristic share the unit character. Short words such as the, and, of, and that appear constantly, so the algorithm should merge the short words early; long words such as electroencephalography, counterrevolutionary, and incomprehensibility appear rarely, so the algorithm should split the long words into smaller, reusable pieces. A good tokenization of this corpus therefore produces few tokens for the repeated words and several tokens for the rare words, and a good tokenization of the corpus can always be reversed to recover the corpus exactly.";
std::regex rgx { R"(\w+\s*|[^\w\s]+\s*|\s+)"};

void addBOS() {
    text = "<BOS>" + text;
}
struct Merge {
    std::uint32_t k1 {};
    std::uint32_t k2 {};
    std::uint32_t v {};
};

int main(){
    addBOS();

    std::regex word_regex(R"(\w+)");
    auto words_begin = std::sregex_iterator(text.begin(),text.end(),rgx);
    auto words_end = std::sregex_iterator();

    std::vector<std::string> words {};
    int counter {0};
    int vocab_size {50000};
    std::vector<std::string> vocab {};
    // std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> merges {};
    std::vector<Merge> merges {};
    std::map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> unmerges {};
    std::map<std::string, int> word_token_freq {};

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

    int next_token_id {256};
    while (vocab.size() < vocab_size) {
        std::map<std::string, int> subword_freq {};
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


        }

    }



    std::cout << text;
    return 0;
}