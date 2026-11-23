import Foundation

/// homr's decoder vocabularies: for each of its six outputs, index → token.
/// Loaded from `homr-vocab.json`, which `scripts/fetch-models.sh` exports from homr (AGPL-3.0).
struct Vocabulary: Decodable {
    let rhythm: [String]
    let pitch: [String]
    let lift: [String]
    let position: [String]
    let articulation: [String]
    let slur: [String]
    let bos: Int
    let eos: Int
    let nonote: Int
    let max_seq_len: Int

    init(contentsOf url: URL) throws {
        self = try JSONDecoder().decode(Vocabulary.self, from: Data(contentsOf: url))
    }
}
