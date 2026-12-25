#include <iostream>
#include <string>
#include <string_view>
#include <regex>
#include <vector>
#include <map>
#include <cstdint>
#include <chrono>
#include <fstream>
#include <unordered_map>
#include <unordered_set>
#include <array>
#include <stdexcept>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

class BPE_Tokenizer {
    public:
        BPE_Tokenizer() {
            for(std::size_t i = 0; i < 256; i++){
                if ((i>=9 && i <=13) || i == 32){
                    table[i] = SPACE;
                }
                else if ((i >= 48 && i <= 57) || (i >= 65 && i <= 90) || (i == 95) || (i >= 97 && i <= 122)){
                    table[i] = WORD;
                }
                else{
                    table[i] = OTHER;
                }
            }
        }
        enum Category : std::uint8_t {SPACE = 0, WORD = 1, OTHER = 2};
        std::string version {"2.00"};
        std::regex rgx { R"(\w+\s*|[^\w\s]+\s*|\s+)"};
        // std::vector<std::string> words {};
        std::vector<std::vector<std::uint32_t>> words_ids {};
        std::size_t vocab_size {32768};
        std::size_t get_vocab_size(){
            return vocab_size;
        }
        std::vector<std::string> vocab {};
        std::vector<std::vector<std::uint32_t>> vocab_ids {};
        struct Merge {
            std::uint32_t k1 {};
            std::uint32_t k2 {};
            std::uint32_t v {};
        };



        std::vector<std::string> vocab_str {};
        std::vector<Merge> merges {};
        
        std::unordered_map<std::uint32_t, std::string> SPECIALS {};
        std::unordered_map<std::string,std::uint32_t> SPECIALS_STR {};
        std::vector<std::string> SPECIALS_ORDER {};

        std::uint32_t get_special_id (const std::string& sp){
            auto it = SPECIALS_STR.find(sp);
            if(it != SPECIALS_STR.end()){
                return it->second;
            } else {
                throw std::runtime_error("Special not contained in specials list: " + sp);
            }
        }

        std::vector<std::uint32_t> decode_OLD(std::vector<std::uint32_t> v,std::vector<Merge> merges,bool skip_special_tokens) {
            for (std::size_t i = 0; i < v.size();i++){
                auto it = SPECIALS.find(v[i]);
                if ((it != SPECIALS.end()) && (skip_special_tokens == true)) {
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



        struct WordStruct {
            // std:string word_text {};
            std::uint64_t freq {};
            std::vector<std::uint32_t> id_seq {};
        };

        std::vector<WordStruct> Vec_Freqs {};
        std::size_t get_Vec_Freqs_size(){
            return Vec_Freqs.size();
        }
        
        std::array<std::uint8_t, 256> table {};

        std::unordered_map<std::string, std::uint32_t> word_token_freq {};
        std::unordered_map<std::string, std::uint32_t> word_token_map {};
        void create_word_token_freq(std::vector<std::string> v_texts) {

            for(std::size_t text_id = 0; text_id < v_texts.size(); text_id++){
                std::string text {v_texts[text_id]};
                auto words_begin = std::sregex_iterator(text.begin(),text.end(),rgx);
                auto words_end = std::sregex_iterator();
                
                for (std::sregex_iterator i = words_begin; i != words_end; ++i)
                {
                    std::smatch match = *i;
                    std::string match_str = match.str();
                    
                    // std::cout << "'" << match_str << "'" << '\n';
                    // words.insert(words.end(),match_str);

                    // words.push_back(match_str);
                    auto it = word_token_map.find(match_str);
                    if (it != word_token_map.end()){
                        // std::uint32_t k = it->second;
                        // Vec_Freqs[k] = {Vec_Freqs[k].freq+1,Vec_Freqs[k].id_seq};
                        Vec_Freqs[it->second].freq += 1;
                    } else {
                        std::uint32_t k = word_token_map.size();
                        word_token_map[match_str] = k;

                        std::vector<std::uint32_t> match_str_ids {};
                        match_str_ids.reserve(match_str.size());
                        for (const unsigned char& c:match_str){
                            match_str_ids.push_back(c);
                        }
                        Vec_Freqs.push_back({1,match_str_ids});
                    }
                }
            }
        }

        std::string decode_full_OLD(std::vector<std::uint32_t> ids,bool skip_special_tokens){
            std::vector<std::uint32_t> decoded_ids{};
            decoded_ids = decode_OLD(ids,merges,true);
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
            // std::cout << text_decoded;
            return text_decoded;
        }



        std::uint32_t next_token_id {256};
        std::vector<std::uint32_t> merge_cout {50, 100, 200, 400, 800, 1000};
        std::uint32_t merge_counter {0};



        std::unordered_map<std::uint64_t, std::uint64_t> pair_counts {};
        std::unordered_map<std::uint64_t, std::unordered_set<std::size_t>> pair_index {};


        std::uint64_t get_packed (std::uint32_t a, std::uint32_t b) const{
            std::uint64_t key = (static_cast<std::uint64_t>(a) << 32) | b;
            return key;
        }

        std::pair<std::uint32_t, std::uint32_t> unpack(std::uint64_t key){
            std::uint32_t a = static_cast<std::uint32_t>(key >> 32);
            std::uint32_t b = static_cast<std::uint32_t>(key);
            return {a, b};
        }


        void train() {
            auto start = std::chrono::steady_clock::now();

            std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint64_t> subword_freqs {};
            // std::pair<std::uint32_t,std::uint32_t> max_subword_freqs_key {};
            
            pair_counts.clear();
            pair_index.clear();
            std::uint32_t merge_counter {0};


            for(std::size_t w = 0; w < Vec_Freqs.size(); w++){
                const auto& word = Vec_Freqs[w];
                if(word.id_seq.size() < 2){
                    continue;
                }
                for (std::size_t j = 0; j + 1 < word.id_seq.size(); j++){

                    std::uint64_t key = get_packed(word.id_seq[j],word.id_seq[j+1]);

                    // std::pair<uint32_t,uint32_t> sw {,word.id_seq[j+1]};
                    pair_index[key].insert(w);
                    auto& entry = pair_counts[key];

                    entry += word.freq;
                    // if (entry > max_subword_freqs) {
                    //     max_subword_freqs = entry;
                    //     max_subword_freqs_key = sw;
                    // }


                    
                }
            }

            while (next_token_id < vocab_size - 6) {
                // std::cout << "In train\n";
                std::pair<std::uint64_t,std::uint64_t> max_subword_freqs_key {0,0};
                std::uint64_t ctr {0};
                
                for (const auto& p_count : pair_counts){
                    if(p_count.second > max_subword_freqs_key.second){
                        max_subword_freqs_key.second = p_count.second;
                        max_subword_freqs_key.first = p_count.first;
                    }else if (p_count.second == max_subword_freqs_key.second ){
                        if (p_count.first < max_subword_freqs_key.first){
                            max_subword_freqs_key.first = p_count.first;
                        }
                        
                    }
                    
                }

                if (max_subword_freqs_key.second == 0){
                    continue;
                } else if (max_subword_freqs_key.second == 1){
                    std::cout << "max_subword_freqs is 1\n";
                    break;
                } else {

                    auto [a,b] = unpack(max_subword_freqs_key.first);
                    // std::ofstream out("output.txt", std::ios::app);
                    // if (!out){
                    //     std::cout << "File could not be opened\n";
                    // }
                    // out << "Merge: " << a << ", " << b << ". Next Token Id: " << next_token_id << '\n';
                    merges.push_back({a,b,next_token_id});
                    
                    merge_counter += 1;
                    if (merge_counter % 2000 == 0){
                        auto now = std::chrono::steady_clock::now();
                        std::chrono::duration<double> elapsed = now - start;
                        std::cout << "Merge Counter at: " << merge_counter << ", elapsed time from start: " << elapsed.count() << std::endl;
                    }
                    
                    const auto& s = pair_index[max_subword_freqs_key.first];
                    std::vector<std::size_t> v_pair_indices(s.begin(), s.end());
                    for (auto& idx : v_pair_indices){

                        //Subtract Step
                        auto& word = Vec_Freqs[idx];
                        for (std::size_t l = 0; l + 1 < word.id_seq.size(); l++){
                            std::uint64_t pair_idx = get_packed(word.id_seq[l],word.id_seq[l+1]);
                            if (pair_counts[pair_idx]  < word.freq){
                                throw std::runtime_error("pair_counts at idx " + std::to_string(pair_idx) +
                                                         "is smaller than word.freq " + std::to_string(word.freq));
                            }
                            pair_counts[pair_idx] -= word.freq;
                        }

                        //Apply Step
                        for (std::size_t l = 0; l + 1 < word.id_seq.size(); l++){
                            if(word.id_seq[l] == a){
                                if(word.id_seq[l+1] == b){
                                    word.id_seq[l] = next_token_id;
                                    word.id_seq.erase(word.id_seq.begin() + l + 1);
                                    ctr += word.freq;
                                }
                            }
                            
                        }        
                        
                        //Add Step
                        for (std::size_t l = 0; l + 1 < word.id_seq.size(); l++){
                            std::uint64_t pair_idx = get_packed(word.id_seq[l],word.id_seq[l+1]);
                            pair_counts[pair_idx] += word.freq;
                            pair_index[pair_idx].insert(idx);
                        }

                    }

                    if (ctr == 0  || ctr > max_subword_freqs_key.second){
                        throw std::runtime_error("check ctr tally against the best count. "
                                                 "best count: " + std::to_string(max_subword_freqs_key.second) +
                                                 " tally: " + std::to_string(ctr));
                    }
                    
                    if(pair_counts[max_subword_freqs_key.first] != 0){
                        throw std::runtime_error("pair_counts[key] not equal to 0 "
                                                 " merge token id " + std::to_string(next_token_id)
                                                 + " merging id " + std::to_string(a) + " and " + std::to_string(b)
                                                 + " leftover count: " + std::to_string(pair_counts[max_subword_freqs_key.first]));
                        
                    }
                    pair_counts.erase(max_subword_freqs_key.first);
                    pair_index.erase(max_subword_freqs_key.first);
                    next_token_id += 1;
                }


            }
            SPECIALS.insert({next_token_id,"<|BOD|>"});
            SPECIALS.insert({next_token_id+1,"<|SYSTEM|>"});
            SPECIALS.insert({next_token_id+2,"<|USER|>"});
            SPECIALS.insert({next_token_id+3,"<|ASSISTANT|>"});
            SPECIALS.insert({next_token_id+4,"<|END|>"});
            SPECIALS.insert({next_token_id+5,"<|PAD|>"});
            
            SPECIALS_STR.insert({"<|BOD|>",next_token_id});
            SPECIALS_STR.insert({"<|SYSTEM|>",next_token_id+1});
            SPECIALS_STR.insert({"<|USER|>",next_token_id+2});
            SPECIALS_STR.insert({"<|ASSISTANT|>",next_token_id+3});
            SPECIALS_STR.insert({"<|END|>",next_token_id+4});
            SPECIALS_STR.insert({"<|PAD|>",next_token_id+5});

            SPECIALS_ORDER.reserve(6);
            SPECIALS_ORDER.push_back("<|BOD|>");
            SPECIALS_ORDER.push_back("<|SYSTEM|>");
            SPECIALS_ORDER.push_back("<|USER|>");
            SPECIALS_ORDER.push_back("<|ASSISTANT|>");
            SPECIALS_ORDER.push_back("<|END|>");
            SPECIALS_ORDER.push_back("<|PAD|>");

            pair_counts.clear();
            pair_index.clear();
            pair_counts = {};
            pair_index = {};

            fill_merge_into();
            BOD_TOKEN = get_special_id("<|BOD|>");
            build_vocab();
        }

        void save_tokenizer(const std::string& path){
            std::ofstream out(path);
            if (!out){
                std::cout << "File could not be opened\n";
            }
            out << "BPE_Tokenizer " << version << '\n';
            out << "merges " << merges.size() << '\n';
            for (auto& m : merges){
                auto& a = m.k1;
                auto& b = m.k2;
                out << a << " " << b << '\n';
            }
            out << "specials " << SPECIALS_ORDER.size() <<'\n';
            for(auto& s : SPECIALS_ORDER){
                out << s << '\n';
            }
        }

        void load_tokenizer(const std::string& path){
            std::ifstream in(path);
            if (!in){
                throw std::runtime_error("Tokenizer could not be loaded. Check if it is a valid file path.");
            }
            std::string label, vers;
            std::size_t count;
            in >> label >> vers;
            if ((label != "BPE_Tokenizer") || (vers != version)){
                throw std::runtime_error("Invalid header encountered when loading tokenizer.");
            }
            
            bool merges_read {false};
            bool specials_read {false};
            while(in >> label){
                if (label == "merges"){
                    in >> count;
                    if (!in){
                        throw std::runtime_error("Invalid merge list.");
                    }
                    merges.clear();
                    merges.reserve(count);
                    next_token_id = 256;
                    std::uint32_t a, b;
                    for(std::size_t m = 0; m < count; m++){
                        in >> a >> b;
                        if (!in){
                            throw std::runtime_error("Invalid merge list.");
                        }
                        if (a >= next_token_id || b >= next_token_id){
                            throw std::runtime_error("Invalid merge, id1 is " + std::to_string(a)
                                                    +" id2 is " + std::to_string(b)
                                                    +" next token id is "+ std::to_string(next_token_id) + ".");
                        }
                        merges.push_back({a,b,next_token_id});
                        next_token_id+=1;
                    }
                    merges_read = true;
                }else if((label == "specials") && (merges_read == true)){
                    in >> count;
                    if (!in){
                        throw std::runtime_error("Invalid specials list.");
                    }
                    std::string spec {};
                    SPECIALS.clear();
                    SPECIALS_STR.clear();
                    SPECIALS_ORDER.clear();
                    SPECIALS.reserve(count);
                    SPECIALS_STR.reserve(count);
                    SPECIALS_ORDER.reserve(count);
                    for(std::size_t s = 0; s < count; s++){

                        in >> spec;
                        if (!in){
                            throw std::runtime_error("Invalid specials list.");
                        }
                        SPECIALS.insert({next_token_id,spec});
                        SPECIALS_STR.insert({spec,next_token_id});
                        SPECIALS_ORDER.push_back(spec);
                        next_token_id +=1;
                    }
                    specials_read = true;
                }
                else {
                    throw std::runtime_error("Invalid file to load a tokenizer.");
                }

            }
            if ((merges_read == false) || (specials_read == false)){
                throw std::runtime_error("Invalid file");
            }

            fill_merge_into();
            BOD_TOKEN = get_special_id("<|BOD|>");
            byte_buffer.clear();
            offsets.clear();
            build_vocab();
        }

        // void decode_Vec_Freqs(){
        //     for(auto& v : Vec_Freqs){
        //         std::cout << decode_full(v.id_seq,true) << '\n';
        //     }
        // }

        // DECODING PROCESS

        std::string byte_buffer {};
        std::vector<std::uint32_t> offsets {};

        std::uint32_t first_special {};

        void build_vocab(){
            byte_buffer.clear();
            offsets.clear();

            for(std::size_t i = 0; i < 256; i++){
                offsets.push_back(byte_buffer.size());
                byte_buffer.push_back(static_cast<char>(i));
            }
            std::uint32_t start {};
            std::uint32_t length {};
            std::string piece {};
            for(const auto& m: merges){
                offsets.push_back(byte_buffer.size());

                start = offsets[m.k1];
                length = offsets[m.k1 + 1] - offsets[m.k1];
                piece = byte_buffer.substr(start, length);
                byte_buffer += piece;

                start = offsets[m.k2];
                length = offsets[m.k2 + 1] - offsets[m.k2];
                piece = byte_buffer.substr(start, length);
                byte_buffer += piece;

            }

            offsets.push_back(byte_buffer.size());
            first_special = merges.size() + 256;
        }



        std::vector<std::vector<std::uint32_t>> batch_encode(std::vector<std::string> vec_docs){
            std::vector<std::vector<std::uint32_t>> vec_enc_docs {};
            vec_enc_docs.reserve(vec_docs.size());
            for (const auto& d : vec_docs){
                vec_enc_docs.push_back(encode(d,true));
            }
            return vec_enc_docs;
        }

        std::vector<std::vector<std::uint32_t>> batch_encode_OLD(std::vector<std::string> vec_docs){
            std::vector<std::vector<std::uint32_t>> vec_enc_docs {};
            vec_enc_docs.reserve(vec_docs.size());
            for (const auto& d : vec_docs){
                vec_enc_docs.push_back(encode_OLD(d,true));
            }
            return vec_enc_docs;
        }
        std::uint32_t BOD_TOKEN {};
        std::vector<std::uint32_t> encode(const std::string& text,bool add_bos){

            std::vector<std::uint32_t> words_tokenized {};
            if (add_bos){
                words_tokenized.push_back(BOD_TOKEN);
            }
            auto chunks = split_into_chunks(text);
            std::vector<uint32_t> enc_chunk {};
            for (const auto& c : chunks){
                enc_chunk = encode_chunk(c);
                words_tokenized.insert(words_tokenized.end(),enc_chunk.begin(),enc_chunk.end());
            }
            return words_tokenized;
        }

        std::vector<std::uint32_t> encode_OLD(std::string text,bool add_bos){

            std::vector<std::uint32_t> words_tokenized {};
            std::vector<std::uint32_t> word_ids {};
            if (add_bos == true){
                std::uint32_t bod_token {};
                for(const auto& entry : SPECIALS){
                    if (entry.second == "<|BOD|>"){
                        bod_token = entry.first;
                        break;
                    }
                }
                word_ids.push_back(bod_token);
            }
            for (unsigned char c : text){

                word_ids.push_back(c);
                
            }
            words_ids.push_back(word_ids);
            words_tokenized.insert(words_tokenized.end(),word_ids.begin(),word_ids.end());

            for (auto& m: merges){

                for (std::size_t i = 0;i < words_tokenized.size(); i++){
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

        std::vector<std::string> batch_decode_OLD(std::vector<std::vector<std::uint32_t>> batch_ids){
            std::vector<std::string> batch_decoded_docs;
            for (const auto& ids : batch_ids){
                batch_decoded_docs.push_back(decode_full_OLD(ids,true));
            }
            return batch_decoded_docs;
        }

        std::vector<std::string> get_split_into_chunks(const std::string& text){
            auto text_chunks = split_into_chunks(text);
            return std::vector<std::string>(text_chunks.begin(), text_chunks.end());
        }
        py::bytes decode(const std::vector<std::uint32_t>& ids, bool skip_special_tokens) const{
            std::string decoded {};
            decode_into(ids.data(),ids.size(),decoded,skip_special_tokens);
            return py::bytes(decoded);
        }
        std::vector<py::bytes> batch_decode(const std::vector<std::vector<std::uint32_t>>& batch, bool skip_special_tokens) const{
            std::vector<py::bytes> batch_decoded {};
            batch_decoded.reserve(batch.size());
            for(const auto& seq: batch){
                std::string out_string {};
                decode_into(seq.data(),seq.size(),out_string,skip_special_tokens);
                batch_decoded.push_back(py::bytes(out_string));
            }
            return batch_decoded;
        }
    private:
        void decode_into(const std::uint32_t* ids, std::size_t n, std::string& out, bool skip_special_tokens) const {
            std::uint32_t n_special = vocab_size - first_special;
            std::size_t total {0};
            for(std::size_t k = 0; k < n; k++){
                std::uint32_t id = ids[k];
                if(id < first_special){
                    total += offsets[id + 1] - offsets[id];
                    
                }
                else if(id < vocab_size){
                    if (!skip_special_tokens){
                        total += SPECIALS_ORDER[id -first_special].size();
                    }
                }
                else {
                    throw std::runtime_error("Invalid ID Type. Unable to find the token used in the vocabulary: " + std::to_string(id));
                }
            }
            out.reserve(out.size() + total);
            for(std::size_t k = 0; k < n; k++){
                std::uint32_t id = ids[k];
                if(id < first_special){
                    out.append(byte_buffer,offsets[id], offsets[id+1]-offsets[id]);
                    
                }
                else if(id < vocab_size){
                    if (!skip_special_tokens){
                        out.append(SPECIALS_ORDER[id - first_special]);
                    }
                }
                else {
                    throw std::runtime_error("Invalid ID Type. Unable to find the token used in the vocabulary: " + std::to_string(id));
                }
            }


        }
        
        std::vector<std::string_view> split_into_chunks(std::string_view text) const {
            std::size_t i {0};
            std::size_t n {text.size()};
            std::size_t start {};
            std::vector<std::string_view> chunks;

            while(i < n){
                start = i;
                auto c = table[static_cast<unsigned char>(text[i])];
                if (c == WORD || c == OTHER){

                    while ( i < n && c == table[static_cast<unsigned char>(text[i])]){
                        i += 1;
                    }
                }
                while ( i < n && SPACE == table[static_cast<unsigned char>(text[i])]){
                        i += 1;
                }

                chunks.push_back(text.substr(start,i - start));
            }
            return chunks;

        }
        std::unordered_map<std::uint64_t, std::uint32_t> merge_into {};

        void fill_merge_into(){
            merge_into.clear();
            merge_into.reserve(merges.size());
            for (auto& m:merges){
                merge_into.insert({get_packed(m.k1,m.k2),m.v});
            }
        }

        std::vector<std::uint32_t> encode_chunk(std::string_view chunk) const {
            const std::uint32_t NOT_FOUND = std::numeric_limits<std::uint32_t>::max();
            std::vector<std::uint32_t> ids {};
            for (unsigned char c : chunk){
                ids.push_back(c);
            }

            while(ids.size() >= 2){
                std::uint32_t id {};
                std::uint32_t smallest_id {NOT_FOUND};
                std::uint32_t smallest_id_pair1 {};
                std::uint32_t smallest_id_pair2 {};
                for (std::size_t i = 0;i + 1< ids.size(); i++){
                    
                    auto it = merge_into.find(get_packed(ids[i],ids[i+1]));
                    if (it == merge_into.end()){
                        continue;
                    }
                    id = it->second;

                    if (id < smallest_id) {
                        smallest_id = id;
                        smallest_id_pair1 = ids[i];
                        smallest_id_pair2 = ids[i+1];
                    }
                }
                if(smallest_id == NOT_FOUND){
                    break;
                }
                for (std::size_t i = 0;i + 1 < ids.size(); i++){

                    if (ids[i] == smallest_id_pair1){
                        if (ids[i+1] == smallest_id_pair2){
                            ids[i] = smallest_id;
                            ids.erase(ids.begin() + i + 1);
                        }
                    }
                    
                }
            }
            return ids;
        }
};

PYBIND11_MODULE(bpe_tokenizer, m) {
    py::class_<BPE_Tokenizer>(m, "BPE_Tokenizer")
        .def(py::init<>())
        .def("create_word_token_freq", &BPE_Tokenizer::create_word_token_freq)
        .def("train", &BPE_Tokenizer::train)
        .def("encode", &BPE_Tokenizer::encode)
        .def("decode", &BPE_Tokenizer::decode)
        .def("batch_encode", &BPE_Tokenizer::batch_encode)
        .def("batch_encode_OLD", &BPE_Tokenizer::batch_encode_OLD)
        .def("batch_decode", &BPE_Tokenizer::batch_decode)
        .def("batch_decode_OLD", &BPE_Tokenizer::batch_decode_OLD)
        // .def("decode_Vec_Freqs", &BPE_Tokenizer::decode_Vec_Freqs)
        .def("get_packed", &BPE_Tokenizer::get_packed)
        .def("unpack", &BPE_Tokenizer::unpack)
        .def("save_tokenizer", &BPE_Tokenizer::save_tokenizer)
        .def("load_tokenizer", &BPE_Tokenizer::load_tokenizer)
        .def("get_Vec_Freqs_size", &BPE_Tokenizer::get_Vec_Freqs_size)
        .def("get_special_id", &BPE_Tokenizer::get_special_id)
        .def("get_vocab_size", &BPE_Tokenizer::get_vocab_size)
        .def("get_split_into_chunks", &BPE_Tokenizer::get_split_into_chunks);
}