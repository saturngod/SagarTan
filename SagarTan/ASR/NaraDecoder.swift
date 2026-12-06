// Derived from Nara SAR's sar_decoder.py and sar_syllables.py (Apache-2.0, Copyright 2026 Nara contributors).
// Modified: ported to Swift. See Credits/ThirdPartyNotices.md.
import Foundation

// Native port of Nara SAR's final decoder (sar_decoder.py, sar_syllables.py):
// CTC prefix beam search (beam 16, top-k 10, alpha 0.6) with the bundled bilingual
// character 6-gram LM and the Burmese structural syllable gate.

// MARK: - Language model

/// The compact "NARALM01" ARPA model: sorted big-endian n-gram keys with (log10 prob, backoff).
nonisolated final class NaraLanguageModel: @unchecked Sendable {
    typealias State = [UInt8] // up to the last 5 token ids

    private struct Block { let offset: Int; let count: Int }

    private let file: MappedFile
    private let start: Int
    private let blocks: [Block]
    private let vocab: [String: UInt8]
    private let unknown: UInt8
    let bos: State
    private var lookupCache: [State: (Float, Float)?] = [:]
    private var advanceCache: [AdvanceKey: (Double, State)] = [:]

    private struct AdvanceKey: Hashable { let state: State; let char: Unicode.Scalar }

    enum LMError: LocalizedError {
        case invalid, missingUnigram
        var errorDescription: String? {
            switch self {
            case .invalid: "The Nara SAR language model is damaged. Delete the model and download it again."
            case .missingUnigram: "The Nara SAR language model is missing a unigram."
            }
        }
    }

    init(url: URL) throws {
        file = try MappedFile(url: url)
        guard file.count > 12, Data(file.bytes(0..<8)) == Data("NARALM01".utf8) else { throw LMError.invalid }
        let length = Int(file.base.loadUnaligned(fromByteOffset: 8, as: UInt32.self).littleEndian)
        guard let header = try JSONSerialization.jsonObject(with: Data(file.bytes(12..<12 + length))) as? [String: Any],
              (header["keyWidth"] as? Int) == 1,
              let words = header["vocab"] as? [String], words.count <= 256,
              let blockList = header["blocks"] as? [[String: Int]]
        else { throw LMError.invalid }
        start = 12 + length
        blocks = blockList.map { Block(offset: $0["offset"] ?? 0, count: $0["count"] ?? 0) }
        vocab = Dictionary(words.enumerated().map { ($1, UInt8($0)) }, uniquingKeysWith: { a, _ in a })
        guard let unk = vocab["<unk>"], let s = vocab["<s>"] else { throw LMError.invalid }
        unknown = unk
        bos = [s]
    }

    /// (log10 probability, backoff) for an exact n-gram, by binary search in its order's block.
    private func lookup(_ ids: State) -> (Float, Float)? {
        guard !ids.isEmpty, ids.count <= blocks.count else { return nil }
        if let cached = lookupCache[ids] { return cached }
        let block = blocks[ids.count - 1]
        let recordSize = ids.count + 8
        let first = start + block.offset
        var low = 0, high = block.count
        var result: (Float, Float)?
        ids.withUnsafeBytes { key in
            while low < high {
                let middle = (low + high) / 2
                let at = first + middle * recordSize
                let order = memcmp(file.base + at, key.baseAddress!, ids.count)
                if order < 0 { low = middle + 1 }
                else if order > 0 { high = middle }
                else {
                    result = (file.base.loadUnaligned(fromByteOffset: at + ids.count, as: Float.self),
                              file.base.loadUnaligned(fromByteOffset: at + ids.count + 4, as: Float.self))
                    break
                }
            }
        }
        if lookupCache.count > 200_000 { lookupCache.removeAll(keepingCapacity: true) }
        lookupCache[ids] = result
        return result
    }

    func advance(_ state: State, _ char: Unicode.Scalar) throws -> (Double, State) {
        let key = AdvanceKey(state: state, char: char)
        if let cached = advanceCache[key] { return cached }
        let word = char == " " ? "▁" : String(char)
        let index = vocab[word] ?? unknown
        var history = state[...]
        var backoff = 0.0
        let score: Double
        while true {
            if let found = lookup(Array(history) + [index]) {
                score = backoff + Double(found.0)
                break
            }
            guard !history.isEmpty else { throw LMError.missingUnigram }
            if let context = lookup(Array(history)) { backoff += Double(context.1) }
            history = history.dropFirst()
        }
        let next = Array((state + [index]).suffix(5))
        if advanceCache.count > 100_000 { advanceCache.removeAll(keepingCapacity: true) }
        advanceCache[key] = (score, next)
        return (score, next)
    }
}

// MARK: - Syllable gate

nonisolated struct NaraSyllableGate {
    struct Part: Hashable { let buffer: [Unicode.Scalar]; let wordInitial: Bool }
    typealias State = Set<Part>

    private static func s(_ v: UInt32) -> Unicode.Scalar { Unicode.Scalar(v)! }
    private static func range(_ a: UInt32, _ b: UInt32) -> Set<Unicode.Scalar> { Set((a...b).map(s)) }

    static let virama = s(0x1039), asat = s(0x103A)
    static let consonants = range(0x1000, 0x1021)
    static let independent = range(0x1023, 0x102A)
    static let symbols = range(0x104C, 0x104F)
    static let extra = range(0x1050, 0x1059).union([s(0x103F)])
    static let onset = consonants.union(independent).union(symbols).union(extra)
    static let asatBase = consonants.union(extra).union(independent)
    static let medials = range(0x103B, 0x103E)
    static let tones: Set<Unicode.Scalar> = [s(0x1037), s(0x1038)]
    static let aa: Set<Unicode.Scalar> = [s(0x102B), s(0x102C)]
    static let marks = range(0x102B, 0x1032).union([s(0x1036), s(0x1037), s(0x1038), s(0x1039), s(0x103A)]).union(medials)
    static let policed = onset.union(range(0x102B, 0x103E))
    static let wordReset: Set<Unicode.Scalar> = [" ", "\t", "\n", "\r", s(0xA0), s(0x200B), s(0x104B), s(0x104A)]
    static let pileups: [Set<Unicode.Scalar>] = [[s(0x102F), s(0x1030)], [s(0x102D), s(0x102E)],
                                                 [s(0x102C), s(0x102B)], [s(0x1031), s(0x1032)]]
    static let maxSyllable = 10

    private var feasibleCache: [Part: Bool] = [:]
    private var doneCache: [Part: Bool] = [:]
    private var stepCache: [StepKey: State?] = [:]
    private struct StepKey: Hashable { let state: State; let char: Unicode.Scalar }

    var start: State { [Part(buffer: [], wordInitial: true)] }

    mutating func step(_ states: State, _ ch: Unicode.Scalar) -> State? {
        let key = StepKey(state: states, char: ch)
        if let cached = stepCache[key] { return cached }
        let result: State?
        if !Self.policed.contains(ch) {
            result = canFinish(states) ? [Part(buffer: [], wordInitial: Self.wordReset.contains(ch))] : nil
        } else {
            var next = State()
            for part in states {
                let grown = Part(buffer: part.buffer + [ch], wordInitial: part.wordInitial)
                if feasible(grown) { next.insert(grown) }
                let nw = part.buffer.isEmpty ? part.wordInitial : false
                let fresh = Part(buffer: [ch], wordInitial: nw)
                if (part.buffer.isEmpty || done(part)) && feasible(fresh) { next.insert(fresh) }
            }
            result = next.isEmpty ? nil : next
        }
        if stepCache.count > 50_000 { stepCache.removeAll(keepingCapacity: true) }
        stepCache[key] = result
        return result
    }

    mutating func canFinish(_ states: State) -> Bool {
        states.contains { $0.buffer.isEmpty || done($0) }
    }

    private mutating func feasible(_ p: Part) -> Bool {
        if let c = feasibleCache[p] { return c }
        let s = p.buffer
        let ok = s.count <= Self.maxSyllable && Self.marksOK(s) && Self.asatOK(s) && Self.onset.contains(s[0])
        feasibleCache[p] = ok
        return ok
    }

    private mutating func done(_ p: Part) -> Bool {
        if let c = doneCache[p] { return c }
        let ok = Self.syllableOK(p.buffer, wordInitial: p.wordInitial)
        doneCache[p] = ok
        return ok
    }

    static func syllableOK(_ s: [Unicode.Scalar], wordInitial: Bool) -> Bool {
        guard !s.isEmpty, s.count <= maxSyllable, onset.contains(s[0]), s.last != virama,
              marksOK(s), asatOK(s) else { return false }
        if wordInitial && noNucleus(s) { return false }
        return true
    }

    /// No doubled marks, vowel pile-ups or onset after asat; at most two asats; medials in order.
    static func marksOK(_ s: [Unicode.Scalar]) -> Bool {
        for i in 1..<max(s.count, 1) {
            let a = s[i - 1], b = s[i]
            if a == b && marks.contains(a) { return false }
            if pileups.contains(where: { $0.contains(a) && $0.contains(b) }) { return false }
            if a == asat && onset.contains(b) { return false }
        }
        if s.filter({ $0 == asat }).count > 2 { return false }
        var last: UInt32 = 0
        for c in s where medials.contains(c) {
            guard c.value > last else { return false }
            last = c.value
        }
        return true
    }

    /// Every asat must be preceded (somewhere up to it) by base + medials* + tone? + asat, or aa + tone? + asat.
    static func asatOK(_ s: [Unicode.Scalar]) -> Bool {
        for (i, c) in s.enumerated() where c == asat {
            if !containsAsatPattern(s[0...i]) { return false }
        }
        return true
    }

    private static func containsAsatPattern(_ s: ArraySlice<Unicode.Scalar>) -> Bool {
        let a = Array(s)
        for j in a.indices {
            var k: Int
            if asatBase.contains(a[j]) {
                k = j + 1
                while k < a.count, medials.contains(a[k]) { k += 1 }
            } else if aa.contains(a[j]) {
                k = j + 1
            } else { continue }
            if k < a.count, tones.contains(a[k]) { k += 1 }
            if k < a.count, a[k] == asat { return true }
        }
        return false
    }

    /// onset + medials* + asat + tone?, the whole syllable.
    private static func noNucleus(_ s: [Unicode.Scalar]) -> Bool {
        guard let first = s.first, onset.contains(first) else { return false }
        var k = 1
        while k < s.count, medials.contains(s[k]) { k += 1 }
        guard k < s.count, s[k] == asat else { return false }
        k += 1
        if k < s.count, tones.contains(s[k]) { k += 1 }
        return k == s.count
    }
}

// MARK: - Beam search

nonisolated final class NaraDecoder: @unchecked Sendable {
    static let beamSize = 16, topK = 10, alpha = 0.6

    private let id2char: [Int: Unicode.Scalar]
    private let lm: NaraLanguageModel
    private var gate = NaraSyllableGate()

    enum DecodeError: LocalizedError {
        case noLegalBeam
        var errorDescription: String? { "Nara SAR's decoder found no valid transcript." }
    }

    init(id2char: [Int: Unicode.Scalar], languageModel: NaraLanguageModel) {
        self.id2char = id2char
        lm = languageModel
    }

    private struct Beam {
        var pb = -Double.infinity
        var pnb = -Double.infinity
        var lm = 0.0
        var state: NaraLanguageModel.State = []
        var gate: NaraSyllableGate.State = []
        var total: Double { NaraDecoder.logsum(pb, pnb) }
        var score: Double { total + NaraDecoder.alpha * lm }
    }

    /// Ordered map so ties sort exactly like the Python dict.
    private struct Beams {
        var keys: [[Unicode.Scalar]] = []
        var items: [Beam] = []
        var index: [[Unicode.Scalar]: Int] = [:]

        mutating func slot(_ key: [Unicode.Scalar]) -> Int {
            if let i = index[key] { return i }
            index[key] = items.count
            keys.append(key)
            items.append(Beam())
            return items.count - 1
        }
    }

    static func logsum(_ a: Double, _ b: Double) -> Double {
        if a == -.infinity { return b }
        if b == -.infinity { return a }
        let high = max(a, b)
        return high + log(exp(a - high) + exp(b - high))
    }

    /// `rows[t]` holds the frame's top-10 (id, logit), highest first.
    func decode(_ rows: [[(Int, Float)]]) throws -> String {
        var beams = Beams()
        let s = beams.slot([])
        beams.items[s] = Beam(pb: 0, pnb: -.infinity, lm: 0, state: lm.bos, gate: gate.start)

        for row in rows {
            let shift = Double(row[0].1)
            var next = Beams()
            for (b, prefix) in beams.keys.enumerated() {
                let beam = beams.items[b]
                let total = beam.total
                let last = prefix.last
                for (id, value) in row {
                    let lp = Double(value) - shift
                    if id == 0 {
                        let i = next.slot(prefix)
                        next.items[i].pb = Self.logsum(next.items[i].pb, total + lp)
                        (next.items[i].lm, next.items[i].state, next.items[i].gate) = (beam.lm, beam.state, beam.gate)
                        continue
                    }
                    guard let char = id2char[id], let nextGate = gate.step(beam.gate, char) else { continue }
                    let (lmScore, lmState) = try lm.advance(beam.state, char)
                    let probability: Double
                    if char == last {
                        let i = next.slot(prefix)
                        next.items[i].pnb = Self.logsum(next.items[i].pnb, beam.pnb + lp)
                        (next.items[i].lm, next.items[i].state, next.items[i].gate) = (beam.lm, beam.state, beam.gate)
                        probability = beam.pb + lp
                    } else {
                        probability = total + lp
                    }
                    let j = next.slot(prefix + [char])
                    next.items[j].pnb = Self.logsum(next.items[j].pnb, probability)
                    (next.items[j].lm, next.items[j].state, next.items[j].gate) = (beam.lm + lmScore, lmState, nextGate)
                }
            }
            guard !next.items.isEmpty else { throw DecodeError.noLegalBeam }
            let order = next.items.indices.sorted {
                let a = next.items[$0].score, b = next.items[$1].score
                return a != b ? a > b : $0 < $1
            }.prefix(Self.beamSize)
            var kept = Beams()
            for i in order {
                let k = kept.slot(next.keys[i])
                kept.items[k] = next.items[i]
            }
            beams = kept
        }

        var best: Int?
        var anyLegal = false
        for i in beams.items.indices where gate.canFinish(beams.items[i].gate) { anyLegal = true; break }
        for i in beams.items.indices where !anyLegal || gate.canFinish(beams.items[i].gate) {
            if best == nil || beams.items[i].score > beams.items[best!].score { best = i }
        }
        guard let best else { throw DecodeError.noLegalBeam }
        var text = String.UnicodeScalarView()
        text.append(contentsOf: beams.keys[best])
        return String(text)
    }
}
