/*
Work in progress.
*/

#include <iostream>
#include <string>
#include <regex>
std::string text = "The tokenization algorithm reads the corpus, and the corpus rewards the algorithm with repetition. Repetition is the foundation of compression: when the algorithm encounters the same characters again and again, it merges the characters into larger and larger units. Consider the words internationalization, internationally, and international; the algorithm should discover that international is a reusable unit, and that internationalization is simply international plus a suffix. Likewise, misunderstanding, understanding, and understandable share the unit understand, while characterization, characteristically, and uncharacteristic share the unit character. Short words such as the, and, of, and that appear constantly, so the algorithm should merge the short words early; long words such as electroencephalography, counterrevolutionary, and incomprehensibility appear rarely, so the algorithm should split the long words into smaller, reusable pieces. A good tokenization of this corpus therefore produces few tokens for the repeated words and several tokens for the rare words, and a good tokenization of the corpus can always be reversed to recover the corpus exactly.";
std::regex rgx { R"(\w+\s*|[^\w\s]+\s*|\s+)"};

void addBOS() {
    text = "<BOS>" + text;
}

int main(){
    addBOS();

    std::regex word_regex(R"(\w+)");
    auto words_begin = std::sregex_iterator(text.begin(),text.end(),rgx);
    auto words_end = std::sregex_iterator();

    for (std::sregex_iterator i = words_begin; i != words_end; ++i)
    {
        std::smatch match = *i;
        std::string match_str = match.str();
        std::cout << "'" << match_str << "'" << '\n';
    }



    std::cout << text;
    return 0;
}