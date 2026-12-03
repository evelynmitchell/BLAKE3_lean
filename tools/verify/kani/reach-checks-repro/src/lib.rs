use core::mem::MaybeUninit;

pub struct Big {
    stage: [MaybeUninit<u8>; 16384],
    len: usize,
}

impl Big {
    pub fn new() -> Self {
        Big { stage: [MaybeUninit::uninit(); 16384], len: 0 }
    }

    /// Copies up to 64 bytes of `input` to the start of the stage.
    pub fn update(&mut self, input: &[u8]) {
        assert!(input.len() <= 64);
        let mut i = 0;
        while i < input.len() {
            self.stage[i].write(input[i]);
            i += 1;
        }
        self.len = input.len();
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(66)]
fn write_and_read() {
    let input: [u8; 64] = kani::any();
    let mut big = Big::new();
    big.update(&input);
    assert!(big.len == 64);
    assert!(unsafe { big.stage[63].assume_init() } == input[63]);
}
