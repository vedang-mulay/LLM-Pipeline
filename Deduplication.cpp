#include <iostream>
#include <string>



class Deduplicator {
    public:
        std::vector<std::size_t> hash_table {};
        std::vector<bool> get_batch_bool(std::vector<std::string> batch){
            bool done = false;
            
            std::vector<bool> batch_bool {};
            std::hash<std::string> hasher {};
            for (int i = 0; i < batch.size(); i++){
                bool found = false;
                for (int ii = 0; ii < hash_table.size() && !found; ii++){
                    if (hash_table[ii] == hasher(batch[i])){
                        batch_bool.push_back(false);
                        found = true;
                        break;
                    }
                }
                if (found == false) {
                    hash_table.push_back(hasher(batch[i]));
                    batch_bool.push_back(true);
                }

            }
            return batch_bool;
        }


};

