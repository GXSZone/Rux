//! Modular Rux `proc_macro` shard (`proc_macro::TokenStream`) for `--crate-type proc-macro`.

pub mod proc_macro {
    pub struct TokenStream {
        pub src: String,
    }

    impl TokenStream {
        #[inline]
        pub fn new() -> TokenStream {
            TokenStream { src: String::new() }
        }

        #[inline]
        pub fn from_str_raw(s: &str) -> TokenStream {
            TokenStream {
                src: String::from(s),
            }
        }

        #[inline]
        pub fn is_empty(&self) -> bool {
            self.src.is_empty()
        }

        #[inline]
        pub fn to_string(&self) -> String {
            String::from(self.src.as_str())
        }
    }

    #[inline]
    pub fn parse_token_stream(s: &str) -> Result<TokenStream, i32> {
        Ok(TokenStream {
            src: String::from(s),
        })
    }
}
